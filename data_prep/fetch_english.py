"""Fetch the English replay buffer (and a disjoint held-out English PPL set).

Streams FineWeb-Edu (sample-10BT) so nothing larger than the target is stored.
Filters: educational score >= 3, language score >= 0.9, >= 500 chars, no
contact details (A1 regex), exact dedup, and 13-gram decontamination.

A stable hash of each ID assigns documents to the held-out test, validation
or replay training pool. Each evaluation set receives up to --heldout-docs.
"""
import argparse
import hashlib
import json
import os
import time
import zlib
from collections.abc import Generator
from contextlib import ExitStack, closing

from data_prep.common import BASE_MODEL, has_contact, open_text, write_json
from data_prep.decontam import NgramIndex


def split_for_id(doc_id: str, every: int) -> str:
    """Disjoint buckets, independent of stream ordering and whether a split is already full."""
    residue = zlib.crc32(doc_id.encode()) % every
    return {0: "heldout", 1: "val"}.get(residue, "train")


def stream_documents(dataset: str, config: str) -> Generator[dict, None, None]:
    """Stream in Hub shard order and close the current file even on early termination."""
    from datasets import load_dataset_builder
    from huggingface_hub import HfFileSystem
    from pyarrow.parquet import ParquetFile

    builder = load_dataset_builder(dataset, name=config)
    paths = builder.config.data_files["train"]
    if not all(path.endswith(".parquet") and path.startswith("hf://") for path in paths):
        yield from builder.as_streaming_dataset(split="train")
        return

    # A threaded Arrow scanner can block macOS shutdown after we stop mid-shard.
    fs = HfFileSystem()
    columns = ["id", "text", "url", "int_score", "language_score"]
    for path in paths:
        with fs.open(path, "rb") as source, ParquetFile(source, pre_buffer=False) as shard:
            for batch in shard.iter_batches(batch_size=512, columns=columns, use_threads=False):
                yield from batch.to_pylist()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/english")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--config", default="sample-10BT")
    p.add_argument("--target-tokens", type=float, default=12e6,
                   help="Qwen tokens for the train replay pool (main run needs ~7.5M)")
    p.add_argument("--heldout-docs", type=int, default=2000)
    p.add_argument("--heldout-every", type=int, default=50)
    p.add_argument("--min-int-score", type=int, default=3)
    p.add_argument("--min-lang-score", type=float, default=0.9)
    p.add_argument("--min-chars", type=int, default=500)
    p.add_argument("--max-chars", type=int, default=20000)
    p.add_argument("--eval-prompts", default="eval/prompts.jsonl")
    p.add_argument("--a1-test", required=True, help="A1 test.txt for overlap checks")
    p.add_argument("--smoke", action="store_true", help="reduced prompts and A1 only for synthetic tests")
    a = p.parse_args()
    if a.heldout_every < 3 or a.heldout_docs <= 0 or a.target_tokens <= 0:
        p.error("Use --heldout-every >= 3 and positive held-out and training budgets")
    index = NgramIndex.for_cpt(a.eval_prompts, a.a1_test, smoke=a.smoke)

    from transformers import AutoTokenizer
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)

    c = dict(seen=0, low_quality=0, length=0, contact=0, duplicate=0, contaminated=0)
    counts = {name: dict(docs=0, tokens=0, bytes=0) for name in ("train", "val", "heldout")}
    hashes = set()
    t0 = time.time()
    batch = []

    def full(name: str) -> bool:
        if name == "train":
            return counts[name]["tokens"] >= a.target_tokens
        return counts[name]["docs"] >= a.heldout_docs

    def flush():
        ids = tok([r["text"] for r in batch], add_special_tokens=False)["input_ids"]
        for r, x in zip(batch, ids):
            split = split_for_id(r["id"], a.heldout_every)
            if full(split):
                continue
            files[split].write(json.dumps(r, ensure_ascii=False) + "\n")
            bucket = counts[split]
            bucket["docs"] += 1
            bucket["tokens"] += len(x)
            bucket["bytes"] += len(r["text"].encode())
        batch.clear()

    with ExitStack() as stack:
        files = {name: stack.enter_context(open_text(os.path.join(a.out, f"{name}.jsonl.gz"), "wt"))
                 for name in counts}
        stream = stack.enter_context(closing(stream_documents(a.dataset, a.config)))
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
            batch.append({"id": str(row.get("id") or h.hex()), "text": text, "url": row.get("url")})
            if len(batch) >= 512:
                flush()
                if c["seen"] % 20480 < 512:
                    print(f"seen {c['seen']:,}; train {counts['train']['tokens'] / 1e6:.1f}M tok; "
                          f"heldout {counts['heldout']['docs']} docs ({time.time() - t0:.0f}s)", flush=True)
                if all(full(name) for name in counts):
                    break
        if batch:
            flush()
    for d in counts.values():
        d["mb"] = round(d.pop("bytes") / 1e6, 2)
    if not all(full(name) for name in counts):
        raise ValueError(f"FineWeb stream exhausted before filling all three splits: {counts}")
    stats = {"source": f"{a.dataset}/{a.config}", "filters": c, **counts,
             "seconds": round(time.time() - t0, 1)}
    write_json(os.path.join(a.out, "fetch_stats.json"), stats)
    print(stats)


if __name__ == "__main__":
    main()
