"""Build the frozen 60-prompt bilingual evaluation set (eval/prompts.jsonl).

  QA             20  hand-written (eval/qa_prompts.jsonl), 10 Urdu + 10 English
  Summarization  20  XL-Sum *test* articles, 10 Urdu + 10 English
  Translation    20  FLORES+ devtest, 10 Urdu->English + 10 English->Urdu
                     (fallback: OPUS-100 en-ur test with --translation-source opus)

Rule used throughout the project: the instruction language is the language the
answer must be in. So Ur->En prompts are instructed in English and En->Ur prompts
in Urdu; `expected_lang` records the required response language.

Run this BEFORE any training and commit the output: it is also the
decontamination reference for the CPT and SFT data.
"""
import argparse
import random

from data_prep.common import clean_text, read_jsonl, write_jsonl, write_json
from data_prep import sources
from data_prep.prompts import validate_prompts

SUM_TEMPLATES = {
    "ur": "درج ذیل خبر کا دو سے تین جملوں میں خلاصہ لکھیں:\n\n{text}",
    "en": "Summarize the following news article in two to three sentences:\n\n{text}",
}
TR_TEMPLATES = {
    "ur2en": "Translate the following Urdu text into English:\n\n{text}",
    "en2ur": "درج ذیل انگریزی متن کا اردو میں ترجمہ کریں:\n\n{text}",
}


def pick_xlsum(language, lang, n, rng, min_words=120, max_words=400):
    pool = [r for r in sources.xlsum(language, "test")
            if min_words <= len(r["text"].split()) <= max_words]
    rng.shuffle(pool)
    out = []
    for r in pool[:n]:
        text = clean_text(r["text"], lang)
        out.append({
            "id": f"sum-{lang}-{len(out) + 1:02d}", "task": "summarization",
            "prompt_lang": lang, "expected_lang": lang,
            "prompt": SUM_TEMPLATES[lang].format(text=text),
            "source_text": text, "reference": clean_text(r["summary"], lang),
            "source": f"xlsum-{language}-test:{r['id']}",
        })
    return out


def pick_translation(n_each, rng, source, min_words=12, max_words=40):
    pairs = sources.flores_pairs("devtest") if source == "flores" else sources.opus_pairs("test")
    pool = [(i, ur, en) for i, ur, en in pairs
            if min_words <= len(en.split()) <= max_words and len(ur.split()) >= min_words]
    rng.shuffle(pool)
    out = []
    for k, (pid, ur, en) in enumerate(pool[:2 * n_each]):
        ur = clean_text(ur, "ur")
        if k < n_each:  # Urdu -> English
            row = {"id": f"tr-ur2en-{k + 1:02d}", "prompt_lang": "en", "expected_lang": "en",
                   "prompt": TR_TEMPLATES["ur2en"].format(text=ur), "source_text": ur, "reference": en}
        else:           # English -> Urdu
            row = {"id": f"tr-en2ur-{k - n_each + 1:02d}", "prompt_lang": "ur", "expected_lang": "ur",
                   "prompt": TR_TEMPLATES["en2ur"].format(text=en), "source_text": en, "reference": ur}
        row.update(task="translation", source=f"{source}:{pid}")
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--qa", default="eval/qa_prompts.jsonl")
    p.add_argument("--output", default="eval/prompts.jsonl")
    p.add_argument("--per-cell", type=int, default=10, help="prompts per task x language")
    p.add_argument("--translation-source", choices=["flores", "opus"], default="flores")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--skip-english-xlsum", action="store_true", help="local smoke tests only")
    a = p.parse_args()
    rng = random.Random(a.seed)

    rows = []
    for r in read_jsonl(a.qa):
        lang = r["prompt_lang"]
        rows.append({"id": r["id"], "task": "qa", "prompt_lang": lang, "expected_lang": lang,
                     "prompt": clean_text(r["prompt"], lang), "reference": clean_text(r["reference"], lang),
                     "source": "hand-written"})
    rows += pick_xlsum("urdu", "ur", a.per_cell, rng)
    if not a.skip_english_xlsum:
        rows += pick_xlsum("english", "en", a.per_cell, rng)
    rows += pick_translation(a.per_cell, rng, a.translation_source)

    validate_prompts(rows, smoke=a.skip_english_xlsum, per_cell=a.per_cell)
    n = write_jsonl(a.output, rows)
    counts = {}
    for r in rows:
        key = f"{r['task']}/{r['expected_lang']}"
        counts[key] = counts.get(key, 0) + 1
    write_json(a.output.replace(".jsonl", "_stats.json"),
               {"total": n, "by_task_lang": counts, "seed": a.seed, "translation_source": a.translation_source})
    print(f"wrote {n} prompts -> {a.output}: {counts}")


if __name__ == "__main__":
    main()
