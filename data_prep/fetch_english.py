"""Fetch the English replay buffer (and a disjoint held-out English PPL set).

Streams FineWeb-Edu (sample-10BT) so nothing larger than the target is stored.
Filters: educational score >= 3, language score >= 0.9, >= 500 chars, no
contact details (A1 regex), exact dedup, and 13-gram decontamination against
the frozen eval prompts (XL-Sum English test articles are BBC pages that can
appear in web crawls).

Each document is routed by a stable hash of its id: 1 in --heldout-every goes to
the held-out set (until --heldout-docs), everything else to train (until
--target-tokens Qwen tokens). The two sets can therefore never overlap.
"""
import argparse
import hashlib
import os
import time
import zlib

from datasets import load_dataset
from transformers import AutoTokenizer

from data_prep.common import BASE_MODEL, has_contact, open_text, write_json
from data_prep.decontam import NgramIndex


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/english")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--config", default="sample-10BT")
    p.add_argument("--target-tokens", type=float, default=40e6,
                   help="Qwen tokens for the train replay pool (main run needs ~25-30M)")
    p.add_argument("--heldout-docs", type=int, default=2000)
    p.add_argument("--heldout-every", type=int, default=50)
    p.add_argument("--min-int-score", type=int, default=3)
    p.add_argument("--min-lang-score", type=float, default=0.9)
    p.add_argument("--min-chars", type=int, default=500)
    p.add_argument("--max-chars", type=int, default=20000)
    p.add_argument("--eval-prompts", default="eval/prompts.jsonl")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    index = NgramIndex.from_eval_prompts(a.eval_prompts) if os.path.exists(a.eval_prompts) else NgramIndex()
    stream = load_dataset(a.dataset, name=a.config, split="train", streaming=True)

    c = dict(seen=0, low_quality=0, length=0, contact=0, duplicate=0, contaminated=0)
    tr = dict(docs=0, tokens=0, bytes=0); ho = dict(docs=0, tokens=0, bytes=0)
    hashes = set(); t0 = time.time(); batch = []
    f_tr = open_text(os.path.join(a.out, "train.jsonl.gz"), "wt")
    f_ho = open_text(os.path.join(a.out, "heldout.jsonl.gz"), "wt")

    def flush():
        import json
        ids = tok([r["text"] for r in batch], add_special_tokens=False)["input_ids"]
        for r, x in zip(batch, ids):
            heldout = zlib.crc32(r["id"].encode()) % a.heldout_every == 0
            bucket, fh = (ho, f_ho) if heldout else (tr, f_tr)
            if heldout and ho["docs"] >= a.heldout_docs:
                continue
            if not heldout and tr["tokens"] >= a.target_tokens:
                continue
            fh.write(json.dumps({"id": r["id"], "text": r["text"], "url": r.get("url")}, ensure_ascii=False) + "\n")
            bucket["docs"] += 1; bucket["tokens"] += len(x); bucket["bytes"] += len(r["text"].encode())
        batch.clear()

    for row in stream:
        c["seen"] += 1
        text = row["text"].strip()
        if row.get("int_score", 5) < a.min_int_score or row.get("language_score", 1) < a.min_lang_score:
            c["low_quality"] += 1; continue
        if not a.min_chars <= len(text) <= a.max_chars:
            c["length"] += 1; continue
        if has_contact(text):
            c["contact"] += 1; continue
        h = hashlib.sha1(text.encode()).digest()
        if h in hashes:
            c["duplicate"] += 1; continue
        hashes.add(h)
        if index.contaminated(text):
            c["contaminated"] += 1; continue
        batch.append({"id": row.get("id") or h.hex(), "text": text, "url": row.get("url")})
        if len(batch) >= 512:
            flush()
            if c["seen"] % 20480 < 512:
                print(f"seen {c['seen']:,}; train {tr['tokens'] / 1e6:.1f}M tok; heldout {ho['docs']} docs "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if tr["tokens"] >= a.target_tokens and ho["docs"] >= a.heldout_docs:
                break
    if batch:
        flush()
    f_tr.close(); f_ho.close()
    for d in (tr, ho):
        d["mb"] = round(d.pop("bytes") / 1e6, 2)
    stats = {"source": f"{a.dataset}/{a.config}", "filters": c, "train": tr, "heldout": ho,
             "seconds": round(time.time() - t0, 1)}
    write_json(os.path.join(a.out, "fetch_stats.json"), stats)
    print(stats)


if __name__ == "__main__":
    main()
