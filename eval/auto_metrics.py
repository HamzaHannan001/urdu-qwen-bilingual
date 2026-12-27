"""Automatic side metrics for the generations (Stage 4.2).

    python -m eval.auto_metrics --gens results/generations --out results/auto_metrics.json

Per response:
  lang_match   reply is in the expected language (data_prep.common.matches_lang, answer thresholds)
  detected     ur / en / mixed (detect_lang); roman_urdu = Urdu expected but reply is Latin script
  repetition   repetition loop: < 30% unique words over >= 50 words, or a 4-gram repeated >= 4 times
  hit_max      generation was cut off at max_new_tokens
  chrf         chrF++ (sacrebleu, word_order=2) against the reference, translation prompts only
  rougeL       ROUGE-L F1 over Unicode word tokens, summarization prompts only. (rouge_score's
               default tokenizer deletes non-ASCII characters, so it would score Urdu as empty.)
Aggregates per model: overall and per task x expected language; corpus chrF++ per direction.
"""
import argparse
import glob
import json
import os
from collections import Counter, defaultdict

from data_prep.common import LATIN, detect_lang, matches_lang, read_jsonl, repetitive, script_ratio, words, write_json, write_jsonl


def lcs_len(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(hyp, ref):
    h, r = words(hyp), words(ref)
    lcs = lcs_len(h, r)
    if lcs == 0:
        return 0.0
    p, rec = lcs / len(h), lcs / len(r)
    return 2 * p * rec / (p + rec)


def has_loop(text, n=4, times=4):
    w = text.split()
    if repetitive(text):
        return True
    grams = Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return bool(grams) and max(grams.values()) >= times


def score_row(r, chrf):
    resp, exp = r["response"], r["expected_lang"]
    out = {"id": r["id"], "model": r["model"], "task": r["task"], "expected_lang": exp,
           "lang_match": matches_lang(resp, exp, "answer") if resp else False,
           "detected": detect_lang(resp) if resp else "empty",
           "roman_urdu": exp == "ur" and script_ratio(resp, LATIN) >= 0.8,
           "repetition": has_loop(resp), "hit_max": bool(r.get("hit_max")),
           "empty": not resp.strip(), "words": len(resp.split())}
    ref = r.get("reference") or ""
    if r["task"] == "translation" and ref:
        out["chrf"] = chrf.sentence_score(resp, [ref]).score
    if r["task"] == "summarization" and ref:
        out["rougeL"] = rouge_l(resp, ref)
    return out


def aggregate(rows):
    def mean(xs):
        xs = list(xs)
        return round(sum(xs) / len(xs), 4) if xs else None

    def block(rs):
        b = {"n": len(rs)}
        for k in ("lang_match", "roman_urdu", "repetition", "hit_max", "empty"):
            b[k] = mean(float(x[k]) for x in rs)
        b["avg_words"] = mean(x["words"] for x in rs)
        for k in ("chrf", "rougeL"):
            vals = [x[k] for x in rs if k in x]
            if vals:
                b[k] = mean(vals)
        return b

    cells = defaultdict(list)
    for x in rows:
        cells[f"{x['task']}-{x['expected_lang']}"].append(x)
    return {"overall": block(rows), "by_cell": {k: block(v) for k, v in sorted(cells.items())}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gens", default="results/generations")
    p.add_argument("--out", default="results/auto_metrics.json")
    a = p.parse_args()
    from sacrebleu.metrics import CHRF
    chrf = CHRF(word_order=2)
    summary, all_rows = {}, []
    for path in sorted(glob.glob(os.path.join(a.gens, "*.jsonl"))):
        gens = list(read_jsonl(path))
        rows = [score_row(r, chrf) for r in gens]
        name = gens[0]["model"] if gens else os.path.basename(path)[:-6]
        summary[name] = aggregate(rows)
        corpus = {}
        for exp in ("en", "ur"):   # Ur->En prompts expect English, En->Ur expect Urdu
            tr = [r for r in gens if r["task"] == "translation" and r["expected_lang"] == exp and r.get("reference")]
            if tr:
                corpus[f"to_{exp}"] = round(chrf.corpus_score([r["response"] for r in tr],
                                                              [[r["reference"] for r in tr]]).score, 2)
        summary[name]["corpus_chrf"] = corpus
        all_rows += rows
        o = summary[name]["overall"]
        print(f"{name:>16}: lang_match {o['lang_match']:.2f}  repetition {o['repetition']:.2f}  "
              f"hit_max {o['hit_max']:.2f}  chrF++ {corpus}")
    write_json(a.out, summary)
    write_jsonl(a.out.replace(".json", "_rows.jsonl"), all_rows)


if __name__ == "__main__":
    main()
