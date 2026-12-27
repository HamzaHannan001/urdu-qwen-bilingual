"""Build the bilingual (Urdu/English) SFT dataset in chat (messages) format.

Sources and caps live in configs/sft_sources.yaml. Every example becomes
    {"id", "messages": [system, user, assistant, ...], "lang", "task", "source"}
where `lang` is the language the assistant must answer in. Rule used project-wide:
the instruction language is the answer language (translation prompts are
instructed in the target language).

Filters (reasons are counted per source in sft_stats.json):
  roles       missing or out-of-order user and assistant turns
  broken      replacement characters / lone surrogates (common in MT'd Aya rows)
  contact     emails / phone numbers / CNIC (A1 regex)
  empty       empty or one-character answers
  lang        answer (or, except translation, the prompt) not in the expected language
              (Urdu answers >= 65% Arabic script, prompts >= 30%)
  repetitive  degenerate answers (unique-word ratio < 0.3)
  duplicate   same first user turn already seen
  contam      shares a 13-gram with eval prompts and A1 test.txt
  too_long    > max_tokens after applying the ChatML template
"""
import argparse
import hashlib
import os
import random
from collections import Counter, defaultdict

import numpy as np
import yaml
from datasets import load_dataset
from transformers import AutoTokenizer

from data_prep import sources
from data_prep.common import (BASE_MODEL, SYSTEM_PROMPT, clean_text, detect_lang, has_contact, matches_lang,
                              is_broken, matches_sft_answer, repetitive, script_ratio, write_json, write_jsonl)
from data_prep.decontam import NgramIndex

SUM_T = {
    "ur": ["درج ذیل خبر کا مختصر خلاصہ لکھیں:\n\n{t}",
           "اس مضمون کے اہم نکات دو تین جملوں میں بیان کریں:\n\n{t}",
           "{t}\n\nاوپر دی گئی خبر کا خلاصہ کیا ہے؟"],
    "en": ["Summarize this article briefly:\n\n{t}",
           "Write a short summary of the following news story:\n\n{t}",
           "{t}\n\nWhat is the main point of the article above? Answer in two sentences."],
}
TR_T = {
    "en2ur": ["درج ذیل جملے کا اردو میں ترجمہ کریں:\n\n{t}", "اس انگریزی متن کو اردو میں لکھیں:\n\n{t}",
              "انگریزی سے اردو میں ترجمہ کریں:\n\n{t}"],
    "ur2en": ["Translate this Urdu sentence into English:\n\n{t}",
              "What does the following Urdu text mean in English?\n\n{t}", "Translate to English:\n\n{t}"],
}


def ex(user, assistant, lang, task, source, sid):
    return {"id": f"{source}:{sid}", "messages": [{"role": "user", "content": user},
                                                    {"role": "assistant", "content": assistant}],
            "lang": lang, "task": task, "source": source}


def sample_indices(n, cap, rng):
    if cap is None or cap < 0 or cap >= n:
        return list(range(n))
    return sorted(rng.sample(range(n), cap))


TRUNC_WORDS = {"ur": 220, "en": 350}  # Urdu costs ~3 Qwen tokens/word vs ~1.3 for English


def truncate_words(text, n=350):
    w = text.split()
    return text if len(w) <= n else " ".join(w[:n]) + " ..."


# --- loaders: each yields examples (before filtering) -----------------------
def load_aya_dataset(cap, rng):
    ds = load_dataset("CohereLabs/aya_dataset", split="train")
    idx = [i for i, l in enumerate(ds.data.column("language").to_pylist()) if l == "Urdu"]
    for i in [idx[j] for j in sample_indices(len(idx), cap, rng)]:
        r = ds[i]
        yield ex(r["inputs"], r["targets"], "ur", "general", "aya_dataset", i)


def load_aya_collection(caps, rng):
    ds = load_dataset("CohereLabs/aya_collection_language_split", "urdu", split="train")
    groups = defaultdict(list)
    for i, name in enumerate(ds.data.column("dataset_name").to_pylist()):
        if name in caps:
            groups[name].append(i)
    for name, cap in caps.items():
        idx = groups.get(name, [])
        if not idx:
            print(f"  aya_collection: no rows for {name!r}")
        for i in [idx[j] for j in sample_indices(len(idx), cap, rng)]:
            r = ds[i]
            yield ex(r["inputs"], r["targets"], "ur", r["task_type"] or "general",
                     "aya_collection/" + name, r["id"])


_BACTRIAN_USED = set()  # ids used as Urdu instructions; kept out of the translation pairs


def load_bactrian(cap, rng):
    rows = list(sources.bactrian("ur"))
    for i in sample_indices(len(rows), cap, rng):
        r = rows[i]
        _BACTRIAN_USED.add(r["id"])
        user = r["instruction"] + (("\n\n" + r["input"]) if r.get("input") else "")
        yield ex(user, r["output"], "ur", "general", "bactrian_ur", r.get("id", i))


_PAR_CACHE = {}


def bactrian_parallel_pool():
    """Aligned (id, urdu, english) prompt texts: Bactrian-X ur prompts are MT of the en ones."""
    if "pool" not in _PAR_CACHE:
        en = {r["id"]: r for r in sources.bactrian("en")}
        pool = []
        for r in sources.bactrian("ur"):
            e = en.get(r["id"])
            if e is None or r["id"] in _BACTRIAN_USED:
                continue
            ur_t = r["instruction"] + ((" " + r["input"]) if r.get("input") else "")
            en_t = e["instruction"] + ((" " + e["input"]) if e.get("input") else "")
            nu, ne = len(ur_t.split()), len(en_t.split())
            if not (6 <= ne <= 80 and 6 <= nu <= 120 and 0.6 <= nu / ne <= 2.5):
                continue
            if "\n" in en_t or "http" in en_t or script_ratio(ur_t) < 0.8 or detect_lang(en_t) != "en":
                continue
            pool.append((r["id"], ur_t, en_t))
        pool.sort()
        _PAR_CACHE["pool"] = pool
    return _PAR_CACHE["pool"]


def load_bactrian_translation(direction, cap, rng):
    pool = bactrian_parallel_pool()
    half = pool[0::2] if direction == "en2ur" else pool[1::2]  # disjoint per direction
    for j in sample_indices(len(half), cap, rng):
        i, ur, en = half[j]
        if direction == "en2ur":
            yield ex(rng.choice(TR_T["en2ur"]).format(t=en), ur, "ur", "translation", "bactrian_en2ur", i)
        else:
            yield ex(rng.choice(TR_T["ur2en"]).format(t=ur), en, "en", "translation", "bactrian_ur2en", i)


def load_xlsum(language, lang, cap, rng):
    rows = [r for r in sources.xlsum(language, "train") if 80 <= len(r["text"].split()) <= 900]
    for i in sample_indices(len(rows), cap, rng):
        r = rows[i]
        user = rng.choice(SUM_T[lang]).format(t=truncate_words(r["text"], TRUNC_WORDS[lang]))
        yield ex(user, r["summary"], lang, "summarization", f"xlsum_{lang}", r["id"])


_OPUS_CACHE = {}


def opus_pool():
    if "pool" not in _OPUS_CACHE:
        ds = load_dataset("Helsinki-NLP/opus-100", "en-ur", split="train")
        pool = []
        for i, t in enumerate(ds["translation"]):
            ur, en = t["ur"].strip(), t["en"].strip()
            nu, ne = len(ur.split()), len(en.split())
            if not (6 <= ne <= 60 and 6 <= nu <= 80 and 0.5 <= nu / ne <= 2.5):
                continue
            if "http" in en or "www." in en or script_ratio(ur) < 0.9 or detect_lang(en) != "en" \
                    or sources.RELIGIOUS.search(en):
                continue
            pool.append((i, ur, en))
        _OPUS_CACHE["pool"] = pool
    return _OPUS_CACHE["pool"]


def load_opus(direction, cap, rng):
    pool = opus_pool()
    # disjoint halves so a sentence pair is never used in both directions
    half = pool[0::2] if direction == "en2ur" else pool[1::2]
    for j in sample_indices(len(half), cap, rng):
        i, ur, en = half[j]
        if direction == "en2ur":
            yield ex(rng.choice(TR_T["en2ur"]).format(t=en), ur, "ur", "translation", "opus_en2ur", i)
        else:
            yield ex(rng.choice(TR_T["ur2en"]).format(t=ur), en, "en", "translation", "opus_ur2en", i)


def load_alpaca(cap, rng):
    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    for i in sample_indices(len(ds), cap, rng):
        r = ds[i]
        user = r["instruction"] + (("\n\n" + r["input"]) if r["input"] else "")
        yield ex(user, r["output"], "en", "general", "alpaca_cleaned", i)


def load_dolly(cap, rng):
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    for i in sample_indices(len(ds), cap, rng):
        r = ds[i]
        user = (r["context"] + "\n\n" + r["instruction"]) if r["context"] else r["instruction"]
        yield ex(user, r["response"], "en", r["category"], "dolly", i)


def load_no_robots(cap, rng):
    ds = load_dataset("HuggingFaceH4/no_robots", split="train")
    for i in sample_indices(len(ds), cap, rng):
        r = ds[i]
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"] if m["role"] != "system"]
        # Distinct conversations can share a prompt_id. Keep the original row index across samples.
        yield {"id": f"no_robots:{r['prompt_id']}:{i}", "messages": msgs, "lang": "en",
               "task": r["category"].lower(), "source": "no_robots"}


def all_examples(cfg, rng):
    u, e = cfg["urdu"], cfg["english"]
    plan = [
        ("aya_dataset", lambda: load_aya_dataset(u.get("aya_dataset", -1), rng)),
        ("aya_collection", lambda: load_aya_collection(u.get("aya_collection") or {}, rng)),
        ("bactrian_ur", lambda: load_bactrian(u.get("bactrian_ur", 0), rng)),
        ("xlsum_ur", lambda: load_xlsum("urdu", "ur", u.get("xlsum_ur", 0), rng)),
        ("bactrian_en2ur", lambda: load_bactrian_translation("en2ur", u.get("bactrian_en2ur", 0), rng)),
        ("opus_en2ur", lambda: load_opus("en2ur", u.get("opus_en2ur", 0), rng)),
        ("alpaca_cleaned", lambda: load_alpaca(e.get("alpaca_cleaned", 0), rng)),
        ("dolly", lambda: load_dolly(e.get("dolly", 0), rng)),
        ("no_robots", lambda: load_no_robots(e.get("no_robots", -1), rng)),
        ("xlsum_en", lambda: load_xlsum("english", "en", e.get("xlsum_en", 0), rng)),
        ("bactrian_ur2en", lambda: load_bactrian_translation("ur2en", e.get("bactrian_ur2en", 0), rng)),
        ("opus_ur2en", lambda: load_opus("ur2en", e.get("opus_ur2en", 0), rng)),
    ]
    for name, fn in plan:
        cap = (u.get(name) if name in u else e.get(name, 0))
        if not cap or (isinstance(cap, dict) and not cap):
            continue
        print(f"loading {name} ...", flush=True)
        yield from fn()


# --- filtering ---------------------------------------------------------------
def check(example, index, seen):
    """Clean in place; return a drop reason or None."""
    roles = [m["role"] for m in example["messages"]]
    if not roles or roles != ["user", "assistant"] * (len(roles) // 2):
        return "roles"
    lang = example["lang"]
    for m in example["messages"]:
        m["content"] = clean_text(m["content"] or "", lang)
    texts = [m["content"] for m in example["messages"]]
    if any(is_broken(t) for t in texts):
        return "broken"
    if any(has_contact(t) for t in texts):
        return "contact"
    answers = [m["content"] for m in example["messages"] if m["role"] == "assistant"]
    if any(len(a) < 2 for a in answers):
        return "empty"
    if not all(matches_sft_answer(a, lang) for a in answers):
        return "lang"
    if example["task"] != "translation":   # translation prompts quote the other language
        if not matches_lang(example["messages"][0]["content"], lang, "prompt"):
            return "lang"
    if any(repetitive(a) for a in answers):
        return "repetitive"
    key = hashlib.sha1(" ".join(example["messages"][0]["content"].lower().split()).encode()).digest()
    if key in seen:
        return "duplicate"
    seen.add(key)
    if index.contaminated("\n".join(texts)):
        return "contam"
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/sft_sources.yaml")
    p.add_argument("--out", default="data/sft")
    p.add_argument("--eval-prompts", default="eval/prompts.jsonl")
    p.add_argument("--smoke", action="store_true", help="expect the reduced smoke prompt set")
    p.add_argument("--a1-test", required=True, help="A1 test.txt: also decontaminate against the held-out Urdu PPL set")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    rng = random.Random(cfg.get("seed", 417))
    index = NgramIndex.from_eval_prompts(a.eval_prompts, smoke=a.smoke)
    index.add_text_file(a.a1_test)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if not tok.chat_template:
        raise SystemExit("tokenizer has no chat template")

    print(f"decontamination index: {len(index):,} 13-grams")

    seen, kept = set(), []
    drops = defaultdict(Counter)
    lengths = []
    for e in all_examples(cfg, rng):
        reason = check(e, index, seen)
        if reason is None:
            e["messages"] = [{"role": "system", "content": SYSTEM_PROMPT}] + e["messages"]
            ids = tok.apply_chat_template(e["messages"], tokenize=True)
            n = len(ids["input_ids"] if hasattr(ids, "keys") else ids)
            if n > cfg.get("max_tokens", 1024):
                reason = "too_long"
            else:
                e["n_tokens"] = n
                lengths.append(n)
                kept.append(e)
        drops[e["source"]]["input"] += 1
        drops[e["source"]][reason or "kept"] += 1

    rng.shuffle(kept)
    n_val = int(len(kept) * cfg.get("val_fraction", 0.05))
    val, train = kept[:n_val], kept[n_val:]
    write_jsonl(os.path.join(a.out, "train.jsonl"), train)
    write_jsonl(os.path.join(a.out, "val.jsonl"), val)

    by = lambda key: dict(Counter(x[key] for x in kept).most_common())  # noqa: E731
    stats = {
        "train": len(train), "val": len(val), "by_lang": by("lang"), "by_task": by("task"),
        "by_source": by("source"), "filter_counts": {k: dict(v) for k, v in drops.items()},
        "tokens": {"mean": float(np.mean(lengths)) if lengths else 0,
                   "p95": float(np.percentile(lengths, 95)) if lengths else 0,
                   "total": int(sum(lengths))},
        "system_prompt": SYSTEM_PROMPT, "config": cfg,
    }
    write_json(os.path.join(a.out, "sft_stats.json"), stats)
    print({k: stats[k] for k in ("train", "val", "by_lang", "tokens")})


if __name__ == "__main__":
    main()
