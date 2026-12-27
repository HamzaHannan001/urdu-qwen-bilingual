"""Build a packed Urdu/English CPT mixture at a given Urdu ratio and token budget.

    python -m data_prep.build_mixture --urdu-ratio 0.75 --total-tokens 30e6 --name u75_30M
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
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, Sequence, Value, concatenate_datasets, load_dataset, load_from_disk
from transformers import AutoTokenizer

from artifacts import file_digest
from data_prep.common import BASE_MODEL, write_json


def tokenized(jsonl, cache, tok, num_proc):
    if not os.path.isfile(jsonl):
        raise FileNotFoundError(f"Missing {jsonl}. Rebuild Stage 1 with separate English validation and test sets.")
    identity = Path(cache, "source.sha256")
    source = file_digest(jsonl)
    if os.path.exists(cache):
        if not identity.is_file() or identity.read_text() != source:
            raise SystemExit(f"Unverified or changed tokenization input {jsonl}. Use a fresh data root.")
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
    identity.write_text(source)
    return load_from_disk(cache)


def take(ds, target, seed):
    """Prefix of a fixed permutation reaching `target` tokens."""
    if target <= 0:
        return ds.select([]), 0
    order = np.random.default_rng(seed).permutation(len(ds))
    cum = np.cumsum(ds.data.column("n_tokens").to_numpy()[order])
    if not len(cum) or cum[-1] < target:
        raise SystemExit(f"Insufficient tokens for the requested language budget of {target:,.0f}.")
    k = int(min(np.searchsorted(cum, target) + 1, len(order)))
    return ds.select(order[:k]), int(cum[k - 1])


def pack(ds, seq_len, max_blocks=0):
    """Pack one continuous token stream so worker and chunk boundaries never discard tokens."""
    tokens = pc.list_flatten(ds.with_format("arrow")[:]["input_ids"]).combine_chunks()
    blocks = len(tokens) // seq_len
    if max_blocks:
        blocks = min(blocks, max_blocks)
    if not blocks:
        raise SystemExit("Not enough tokens to pack one sequence.")
    offsets = np.arange(blocks + 1, dtype=np.int32) * seq_len
    packed = pa.ListArray.from_arrays(offsets, tokens.slice(0, blocks * seq_len))
    return Dataset(pa.table({"input_ids": packed}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data")
    p.add_argument("--urdu-ratio", type=float, default=0.75)
    p.add_argument("--total-tokens", type=float, default=30e6)
    p.add_argument("--name", help="output folder name under <data-root>/mixtures (default u{ratio}_{tokens}M)")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--seed", type=int, default=1234, help="document-order seed, keep fixed across ablations")
    p.add_argument("--num-proc", type=int, default=os.cpu_count())
    p.add_argument("--build-val", action="store_true", help="build val_ur and val_en instead of a mixture")
    p.add_argument("--val-max-blocks", type=int, default=500, help="cap each val set (eval speed)")
    a = p.parse_args()

    if a.seq_len <= 0 or a.total_tokens < a.seq_len or not 0 <= a.urdu_ratio <= 1:
        p.error("Check the sequence length, token budget and Urdu ratio.")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    root = a.data_root
    cache = os.path.join(root, "cache", "separate-val")
    mix_dir = os.path.join(root, "mixtures")

    if a.build_val:
        for name, src in (("val_ur", "urdu/val.jsonl.gz"), ("val_en", "english/val.jsonl.gz")):
            ds = tokenized(os.path.join(root, src), os.path.join(cache, name + "_tok"), tok, a.num_proc)
            packed = pack(ds, a.seq_len, a.val_max_blocks)
            packed.save_to_disk(os.path.join(mix_dir, name))
            print(f"{name}: {len(packed)} blocks x {a.seq_len}")
        return

    ur = tokenized(os.path.join(root, "urdu/train.jsonl.gz"), os.path.join(cache, "urdu_train_tok"), tok, a.num_proc)
    en = tokenized(os.path.join(root, "english/train.jsonl.gz"), os.path.join(cache, "english_train_tok"), tok, a.num_proc)
    ur_target = round(a.total_tokens * a.urdu_ratio)
    ur_sel, ur_tok = take(ur, ur_target, a.seed)
    en_sel, en_tok = take(en, int(a.total_tokens) - ur_target, a.seed + 1)
    parts = [d for d in (ur_sel, en_sel) if len(d)]
    mixed = concatenate_datasets(parts).shuffle(seed=a.seed).flatten_indices()
    packed = pack(mixed, a.seq_len, int(a.total_tokens) // a.seq_len)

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
