"""Prepare the Urdu CPT corpus from the Assignment 1 splits.

A1 already removed HTML, repaired mojibake, normalized Unicode, filtered by
language and removed *exact* duplicates. This step adds what A1 lacked:

  1. Idempotent re-normalization check (A1 normalize()).
  2. MinHash-LSH near-duplicate removal on train (word 5-gram shingles,
     Jaccard >= 0.8 by default).
  3. Leak removal: train documents that near-duplicate any val/test document
     are dropped, so the held-out Urdu PPL set (test) stays clean.
  4. Decontamination: train documents sharing a 13-gram with the frozen eval
     prompts / references are dropped.

val and test are never modified (they remain the A1 reference splits).
Outputs: <out>/{train,val,test}.jsonl.gz with {"id", "text"} and <out>/prepare_stats.json.
"""
import argparse
import hashlib
import os
import time
from multiprocessing import Pool

from datasketch import LeanMinHash, MinHash, MinHashLSH

from data_prep.common import EOT, write_json, open_text
from data_prep.corpus_io import text_chunks
from data_prep.decontam import NgramIndex
from data_prep.normalize import normalize

_INDEX = None
_NUM_PERM = 128
_SHINGLE = 5


def _init(prompts_path, num_perm, shingle):
    # Each worker builds its own index: str hashes differ between spawned processes.
    global _INDEX, _NUM_PERM, _SHINGLE
    _NUM_PERM, _SHINGLE = num_perm, shingle
    _INDEX = NgramIndex.from_eval_prompts(prompts_path) if prompts_path else NgramIndex()


def minhash(text):
    toks = text.split()
    if len(toks) < _SHINGLE:
        shingles = {" ".join(toks)}
    else:
        shingles = {" ".join(toks[i:i + _SHINGLE]) for i in range(len(toks) - _SHINGLE + 1)}
    m = MinHash(num_perm=_NUM_PERM, seed=1)
    m.update_batch([s.encode("utf-8") for s in shingles])
    return LeanMinHash(m)  # compact and picklable


def _work(args):
    idx, raw, check_contam = args
    text = normalize(raw)
    contaminated = check_contam and _INDEX.contaminated(text)
    return idx, text, text != raw, contaminated, (None if contaminated else minhash(text))


def read_docs(path):
    for chunk in text_chunks(path):
        text = chunk.replace(EOT, "").strip()
        if text:
            yield text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a1-dir", required=True, help="folder with A1 train.txt, val.txt, test.txt")
    p.add_argument("--out", default="data/urdu")
    p.add_argument("--eval-prompts", default="eval/prompts.jsonl")
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--num-perm", type=int, default=128)
    p.add_argument("--shingle", type=int, default=5)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--max-train-docs", type=int, default=0, help="0 = all (use small values for tests)")
    a = p.parse_args()
    if a.eval_prompts and not os.path.exists(a.eval_prompts):
        raise SystemExit(f"{a.eval_prompts} missing: run build_eval_prompts first (decontamination reference)")

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    lsh =MinHashLSH(threshold=a.threshold, num_perm=a.num_perm)
    stats = {"threshold": a.threshold, "num_perm": a.num_perm, "shingle_words": a.shingle}
    examples = []
    with Pool(a.workers, initializer=_init, initargs=(a.eval_prompts, a.num_perm, a.shingle)) as pool:
        # 1. Held-out splits: copied unchanged, indexed in the LSH as protected keys.
        for split in ("val", "test"):
            n = b = 0
            with open_text(os.path.join(a.out, f"{split}.jsonl.gz"), "wt") as out:
                jobs = ((i, d, False) for i, d in enumerate(read_docs(os.path.join(a.a1_dir, f"{split}.txt"))))
                for i, text, _, _, hv in pool.imap(_work, jobs, chunksize=64):
                    lsh.insert(f"{split}:{i}", hv, check_duplication=False)
                    out.write(_row(f"a1-{split}-{i}", text))
                    n += 1; b += len(text.encode("utf-8"))
            stats[split] = {"documents": n, "mb": round(b / 1e6, 3)}
            print(f"{split}: {n:,} docs indexed", flush=True)

        # 2. Train: decontaminate, drop leaks and near-duplicates.
        c = dict(input_docs=0, input_bytes=0, renormalized=0, contaminated=0, contaminated_bytes=0,
                 leak_vs_heldout=0, leak_bytes=0, near_dup=0, near_dup_bytes=0, exact_dup=0,
                 kept_docs=0, kept_bytes=0)
        seen = set()
        docs = read_docs(os.path.join(a.a1_dir, "train.txt"))
        jobs = ((i, d, True) for i, d in enumerate(docs) if not a.max_train_docs or i < a.max_train_docs)
        with open_text(os.path.join(a.out, "train.jsonl.gz"), "wt") as out:
            for i, text, changed, contam, hv in pool.imap(_work, jobs, chunksize=64):
                size = len(text.encode("utf-8"))
                c["input_docs"] += 1; c["input_bytes"] += size; c["renormalized"] += changed
                if contam:
                    c["contaminated"] += 1; c["contaminated_bytes"] += size; continue
                digest = hashlib.sha1(text.encode("utf-8")).digest()
                if digest in seen:
                    c["exact_dup"] += 1; c["near_dup_bytes"] += size; continue
                m = hv
                hits = lsh.query(m)
                if hits:
                    leak = [h for h in hits if not h.startswith("train:")]
                    if leak:
                        c["leak_vs_heldout"] += 1; c["leak_bytes"] += size
                    else:
                        c["near_dup"] += 1; c["near_dup_bytes"] += size
                    if len(examples) < 30:
                        examples.append({"dropped": f"train:{i}", "matched": hits[:3], "kind": "leak" if leak else "near_dup",
                                         "snippet": text[:200]})
                    continue
                seen.add(digest)
                lsh.insert(f"train:{i}", m, check_duplication=False)
                out.write(_row(f"a1-train-{i}", text))
                c["kept_docs"] += 1; c["kept_bytes"] += size
                if c["input_docs"] % 20000 == 0:
                    print(f"train: {c['input_docs']:,} processed, {c['kept_docs']:,} kept "
                          f"({time.time() - t0:.0f}s)", flush=True)
    c = {k: (round(v / 1e6, 3) if k.endswith("bytes") else v) for k, v in c.items()}
    c = {k.replace("bytes", "mb"): v for k, v in c.items()}
    stats["train"] = c
    stats["dropped_examples"] = examples
    stats["seconds"] = round(time.time() - t0, 1)
    write_json(os.path.join(a.out, "prepare_stats.json"), stats)
    print({k: v for k, v in stats.items() if k != "dropped_examples"})


def _row(doc_id, text):
    import json
    return json.dumps({"id": doc_id, "text": text}, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    main()
