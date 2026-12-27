"""Build a packed Urdu/English CPT mixture at a given Urdu ratio and token budget.

    python -m data_prep.build_mixture --urdu-ratio 0.75 --total-tokens 100e6 --name u75_100M
    python -m data_prep.build_mixture --build-val          # val_ur / val_en eval sets

Design (keeps the RQ1 ablation controlled):
  * Both pools are tokenized once with the Qwen tokenizer and cached; each
    document ends with <|endoftext|> (Qwen EOS, id 151643).
  * Documents are taken from ONE fixed seeded permutation per language, so a
    smaller budget is always a prefix of a larger one: mixes differ only in how
    many Urdu vs English documents they take, never in which ones.
  * The selected documents are shuffled together and packed into contiguous
    --seq-len blocks (packing across document boundaries, standard for CPT).
Outputs a `datasets` folder with one int32 `input_ids` column plus stats.json.
"""
import argparse
import os

import numpy as np
from datasets import Sequence, Value, concatenate_datasets, load_dataset, load_from_disk
from transformers import AutoTokenizer

from data_prep.common import BASE_MODEL, write_json


def tokenized(jsonl, cache, tok, num_proc):
    if os.path.exists(cache):
        return load_from_disk(cache)
    ds = load_dataset("json", data_files=jsonl, split="train")
    eos = tok.eos_token_id if tok.eos_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")

    def fn(batch):
        ids = tok(batch["text"], add_special_tokens=False)["input_ids"]
        ids = [x + [eos] for x in ids]
        return {"input_ids": ids, "n_tokens": [len(x) for x in ids]}

    ds = ds.map(fn, batched=True, num_proc=num_proc, remove_columns=[c for c in ds.column_names if c != "id"],
                desc=f"tokenize {os.path.basename(jsonl)}")
    ds = ds.cast_column("input_ids", Sequence(Value("int32")))
    ds.save_to_disk(cache)
    return load_from_disk(cache)


def take(ds, target, seed):
    """Prefix of a fixed permutation reaching `target` tokens."""
    if target <= 0:
        return ds.select([]), 0
    order = np.random.default_rng(seed).permutation(len(ds))
    cum = np.cumsum(ds.data.column("n_tokens").to_numpy()[order])
    if cum[-1] < target:
        print(f"WARNING: pool has only {cum[-1]:,} tokens < requested {int(target):,}; using all of it")
    k = int(min(np.searchsorted(cum, target) + 1, len(order)))
    return ds.select(order[:k]), int(cum[k - 1])


def pack(ds, seq_len, num_proc, max_blocks=0):
    def fn(batch):
        flat = [t for x in batch["input_ids"] for t in x]
        n = len(flat) // seq_len
        return {"input_ids": [flat[i * seq_len:(i + 1) * seq_len] for i in range(n)]}
    out = ds.map(fn, batched=True, batch_size=1000, num_proc=num_proc,
                 remove_columns=ds.column_names, desc="pack")
    out = out.cast_column("input_ids", Sequence(Value("int32")))
    if max_blocks and len(out) > max_blocks:
        out = out.select(range(max_blocks))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data")
    p.add_argument("--urdu-ratio", type=float, default=0.75)
    p.add_argument("--total-tokens", type=float, default=100e6)
    p.add_argument("--name", help="output folder name under <data-root>/mixtures (default u{ratio}_{tokens}M)")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--seed", type=int, default=1234, help="document-order seed, keep fixed across ablations")
    p.add_argument("--num-proc", type=int, default=os.cpu_count())
    p.add_argument("--build-val", action="store_true", help="build val_ur and val_en instead of a mixture")
    p.add_argument("--val-max-blocks", type=int, default=500, help="cap each val set (eval speed)")
    a = p.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    root = a.data_root
    cache = os.path.join(root, "cache")
    mix_dir = os.path.join(root, "mixtures")

    if a.build_val:
        for name, src in (("val_ur", "urdu/val.jsonl.gz"), ("val_en", "english/heldout.jsonl.gz")):
            ds = tokenized(os.path.join(root, src), os.path.join(cache, name + "_tok"), tok, a.num_proc)
            packed = pack(ds, a.seq_len, a.num_proc, a.val_max_blocks)
            packed.save_to_disk(os.path.join(mix_dir, name))
            print(f"{name}: {len(packed)} blocks x {a.seq_len}")
        return

    ur = tokenized(os.path.join(root, "urdu/train.jsonl.gz"), os.path.join(cache, "urdu_train_tok"), tok, a.num_proc)
    en = tokenized(os.path.join(root, "english/train.jsonl.gz"), os.path.join(cache, "english_train_tok"), tok, a.num_proc)
    ur_sel, ur_tok = take(ur, a.total_tokens * a.urdu_ratio, a.seed)
    en_sel, en_tok = take(en, a.total_tokens * (1 - a.urdu_ratio), a.seed + 1)
    parts = [d for d in (ur_sel, en_sel) if len(d)]
    mixed = concatenate_datasets(parts).shuffle(seed=a.seed).flatten_indices()
    packed = pack(mixed, a.seq_len, a.num_proc)

    name = a.name or f"u{round(a.urdu_ratio * 100)}_{a.total_tokens / 1e6:g}M"
    out = os.path.join(mix_dir, name)
    packed.save_to_disk(out)
    stats = {
        "name": name, "seq_len": a.seq_len, "seed": a.seed, "requested_total_tokens": int(a.total_tokens),
        "requested_urdu_ratio": a.urdu_ratio,
        "urdu": {"documents": len(ur_sel), "tokens": ur_tok, "pool_documents": len(ur)},
        "english": {"documents": len(en_sel), "tokens": en_tok, "pool_documents": len(en)},
        "realized_urdu_ratio": round(ur_tok / max(1, ur_tok + en_tok), 4),
        "blocks": len(packed), "packed_tokens": len(packed) * a.seq_len,
    }
    write_json(os.path.join(out, "mixture_stats.json"), stats)
    print(stats)


if __name__ == "__main__":
    main()
