"""Strided sliding-window perplexity and bits-per-byte (Stage 4.1).

    python -m eval.perplexity \
        --model base=Qwen/Qwen2.5-0.5B --model sft-on-cpt=runs/sft-on-cpt/final \
        --dataset ur=data/urdu/test.jsonl.gz --dataset en_fineweb=data/english/heldout.jsonl.gz \
        --dataset en_wikitext=hf:wikitext --max-tokens 200000 --out results/ppl

Datasets: *.jsonl[.gz] with a "text" field, a *.txt file with documents separated by
<|endoftext|> (the A1 format), or hf:wikitext (wikitext-103-raw-v1 test, split into articles).

Method: documents are tokenized separately and joined as  EOS d1 EOS d2 EOS ...; windows of
--context tokens advance by --stride and only the new tokens of each window are scored, so
every document token is scored exactly once with >= context-stride tokens of history.
EOS targets are not scored, so  bpb = sum(NLL) / ln 2 / UTF-8 bytes of the scored documents,
which is comparable across tokenizers (e.g. with the A1 BPE analysis). PPL is token-level
and comparable between our models because they all share the Qwen tokenizer.

One JSON per model in --out; models already evaluated on a dataset are skipped (resumable).
"""
import argparse
import inspect
import json
import math
import os
import re
import time

import torch
import torch.nn.functional as F

from artifacts import file_digest, model_files
from data_prep.common import EOT, open_text, read_jsonl
from eval.models import load, parse_specs
from train import device


def load_docs(spec, wikitext_revision=None):
    if spec == "hf:wikitext":
        from datasets import load_dataset
        rows = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test",
                            streaming=True, revision=wikitext_revision)
        docs, cur = [], []
        for row in rows:
            line = row["text"]
            if re.match(r"^ = [^=].* = \n?$", line) and cur:   # top-level article title
                docs.append("".join(cur).strip())
                cur = []
            cur.append(line)
        docs.append("".join(cur).strip())
        return [d for d in docs if d]
    if spec.endswith(".txt"):
        with open_text(spec) as f:
            return [d.strip() for d in f.read().split(EOT) if d.strip()]
    return [r["text"].strip() for r in read_jsonl(spec) if r.get("text", "").strip()]


def build_stream(docs, tok, max_tokens):
    eos = tok.convert_tokens_to_ids(EOT)
    ids, used_bytes, n_docs = [eos], 0, 0
    for d in docs:
        x = tok(d, add_special_tokens=False)["input_ids"]
        if max_tokens and len(ids) + len(x) + 1 > max_tokens and n_docs:
            break
        ids += x + [eos]
        used_bytes += len(d.encode("utf-8"))
        n_docs += 1
    return torch.tensor(ids), used_bytes, n_docs


@torch.no_grad()
def strided_nll(model, ids, eos_id, context, stride, batch_size):
    """Sum of NLL (nats) and number of scored tokens."""
    windows, prev_end = [], 0
    for begin in range(0, len(ids), stride):
        end = min(begin + context, len(ids))
        windows.append((begin, end, end - prev_end))
        prev_end = end
        if end == len(ids):
            break
    supports_tail = "logits_to_keep" in inspect.signature(model.forward).parameters
    total, count = 0.0, 0
    for i in range(0, len(windows), batch_size):
        chunk = windows[i:i + batch_size]
        width = max(e - b for b, e, _ in chunk)
        inp = torch.full((len(chunk), width), eos_id, dtype=torch.long)
        tgt = torch.full((len(chunk), width), -100, dtype=torch.long)
        att = torch.zeros((len(chunk), width), dtype=torch.long)
        for j, (b, e, new) in enumerate(chunk):
            seg = ids[b:e]
            inp[j, :len(seg)], att[j, :len(seg)] = seg, 1
            lab = seg.clone()
            lab[:len(seg) - new] = -100        # context-only tokens
            lab[lab == eos_id] = -100          # document separators are not scored
            tgt[j, :len(seg)] = lab
        # Each new target uses the preceding logit. Keep the full attention context,
        # but avoid the large vocabulary projection and fp32 loss on the shared prefix.
        start = max(0, min(e - b - new for b, e, new in chunk) - 1)
        targets = tgt[:, start + 1:]
        count += int((targets != -100).sum())
        targets = targets.to(model.device)
        kwargs = {"logits_to_keep": width - start} if supports_tail else {}
        logits = model(input_ids=inp.to(model.device), attention_mask=att.to(model.device),
                       use_cache=False, **kwargs).logits
        if not supports_tail:
            logits = logits[:, start:]
        for row, labels in zip(logits, targets):  # bound fp32 memory to one row
            total += F.cross_entropy(row[:-1].float(), labels, ignore_index=-100, reduction="sum").item()
    return total, count


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--dataset", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--wikitext-revision", help="Hub revision for the hf:wikitext test split")
    p.add_argument("--max-tokens", type=int, default=200_000, help="per dataset (0 = all)")
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--stride", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--out", default="results/ppl")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    datasets = parse_specs(a.dataset)
    doc_cache = {}
    inputs = {d: {"source": spec, "digest": None if spec == "hf:wikitext" else file_digest(spec),
                  "context": a.context, "stride": a.stride, "max_tokens": a.max_tokens}
              for d, spec in datasets.items()}
    if a.wikitext_revision:
        for item in inputs.values():
            if item["source"] == "hf:wikitext":
                item["revision"] = a.wikitext_revision
    for name, path in parse_specs(a.model).items():
        out_path = os.path.join(a.out, f"{name}.json")
        res = json.load(open(out_path)) if os.path.exists(out_path) and not a.overwrite else {}
        weights = model_files(path)
        if res.get("_model") != path or res.get("_model_files") != weights:
            res = {}
        todo = [d for d in datasets if res.get(d, {}).get("inputs") != inputs[d]]
        if not todo:
            print(f"{name}: done already")
            continue
        model, tok = load(path)
        eos = tok.convert_tokens_to_ids(EOT)
        for d in todo:
            if d not in doc_cache:
                doc_cache[d] = load_docs(datasets[d], a.wikitext_revision)
            ids, n_bytes, n_docs = build_stream(doc_cache[d], tok, a.max_tokens)
            t0 = time.time()
            nll, n = strided_nll(model, ids, eos, a.context, a.stride, a.batch_size)
            res[d] = {"inputs": inputs[d], "ppl": math.exp(nll / n), "bpb": nll / math.log(2) / n_bytes, "nll_per_token": nll / n,
                      "scored_tokens": n, "bytes": n_bytes, "docs": n_docs, "bytes_per_token": n_bytes / n,
                      "context": a.context, "stride": a.stride, "seconds": round(time.time() - t0, 1)}
            print(f"{name:>16} {d:>12}: ppl {res[d]['ppl']:.3f}  bpb {res[d]['bpb']:.4f}  ({n} tokens)")
            res["_model"] = path
            res["_model_files"] = weights
            with open(out_path, "w") as f:
                json.dump(res, f, indent=2)
        del model
        device.empty_cache()


if __name__ == "__main__":
    main()
