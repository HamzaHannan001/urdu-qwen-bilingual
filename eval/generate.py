"""Generate responses to the frozen evaluation prompts (Stage 4.2).

    python -m eval.generate --model sft-on-cpt=runs/sft-on-cpt/final --model sft-on-base=runs/sft-on-base/final \
        --model instruct=Qwen/Qwen2.5-0.5B-Instruct --out results/generations
    python -m eval.generate --model base=Qwen/Qwen2.5-0.5B --mode fewshot --out results/generations

Identical settings for every model: greedy decoding, max_new_tokens 512, repetition_penalty 1.1.
  chat     the model's ChatML template with the project SYSTEM_PROMPT (SFT models, Instruct)
  fewshot  raw base/CPT models: two fixed demonstrations (one per language, not from the eval set)
Writes results/generations/<name>.jsonl (one row per prompt); finished models are skipped.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from artifacts import file_digest, model_files
from data_prep.common import SYSTEM_PROMPT, read_jsonl, write_jsonl
from eval.models import load, parse_specs
from train import device

FEWSHOT = [
    ("Give one tip for saving water at home.",
     "Turn off the tap while brushing your teeth; it can save several litres of water every day."),
    ("بارش کے موسم میں صحت کا خیال رکھنے کا ایک طریقہ بتائیں۔",
     "بارش کے موسم میں پانی ابال کر پئیں، کیونکہ اس موسم میں آلودہ پانی سے پھیلنے والی بیماریاں عام ہوتی ہیں۔"),
]
FS_STOP = ["### Instruction", "\n### "]


def fewshot_prompt(user):
    demo = "".join(f"### Instruction:\n{q}\n\n### Response:\n{r}\n\n" for q, r in FEWSHOT)
    return f"{demo}### Instruction:\n{user}\n\n### Response:\n"


def chat_prompt(tok, user):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def cut_fewshot(text):
    for s in FS_STOP:
        i = text.find(s)
        if i >= 0:
            text = text[:i]
    return text.strip()


@torch.no_grad()
def generate_all(model, tok, rows, mode, max_new_tokens, batch_size, repetition_penalty):
    eos = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    texts = [chat_prompt(tok, r["prompt"]) if mode == "chat" else fewshot_prompt(r["prompt"]) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: -len(texts[i]))   # similar lengths per batch
    out = [None] * len(rows)
    extra = {"stop_strings": FS_STOP, "tokenizer": tok} if mode == "fewshot" else {}
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        t0 = time.time()
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                             top_k=None, repetition_penalty=repetition_penalty, eos_token_id=eos,
                             pad_token_id=eos[1], **extra)
        dt = (time.time() - t0) / len(idx)
        for k, i in enumerate(idx):
            new = gen[k, enc["input_ids"].shape[1]:].tolist()
            first_eos = next((j for j, t in enumerate(new) if t in eos), None)
            n_new = len(new) if first_eos is None else first_eos + 1
            hit_max = first_eos is None and len(new) >= max_new_tokens   # cut off, not finished
            resp = tok.decode(new[:n_new], skip_special_tokens=True)
            if mode == "fewshot":
                resp = cut_fewshot(resp)
            out[i] = {"response": resp.strip(), "new_tokens": n_new, "hit_max": hit_max, "seconds": round(dt, 2)}
    return out


def reusable_output(path: Path, metadata: Path, settings: dict) -> bool:
    """A row count alone cannot distinguish two different frozen prompts or models."""
    if not path.exists() or not metadata.exists():
        return False
    saved = json.loads(metadata.read_text(encoding="utf-8"))
    return saved == {**settings, "output_digest": file_digest(path)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--mode", choices=["chat", "fewshot"], default="chat")
    p.add_argument("--prompts", default="eval/prompts.jsonl")
    p.add_argument("--out", default="results/generations")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="first N prompts only (tests)")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    rows = list(read_jsonl(a.prompts))
    if a.limit:
        rows = rows[:a.limit]
    for name, path in parse_specs(a.model).items():
        out_path = Path(a.out, f"{name}.jsonl")
        metadata = Path(a.out, f"{name}.meta.json")
        settings = {"model": path, "model_files": model_files(path), "prompts": file_digest(a.prompts),
                    "mode": a.mode, "limit": a.limit, "max_new_tokens": a.max_new_tokens,
                    "repetition_penalty": a.repetition_penalty, "decoding": "greedy",
                    "template": SYSTEM_PROMPT if a.mode == "chat" else fewshot_prompt("")}
        if not a.overwrite and reusable_output(out_path, metadata, settings):
            print(f"{name}: done already")
            continue
        model, tok = load(path, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = "<|endoftext|>"
        t0 = time.time()
        gens = generate_all(model, tok, rows, a.mode, a.max_new_tokens, a.batch_size, a.repetition_penalty)
        keep = ("id", "task", "prompt_lang", "expected_lang", "prompt", "reference")
        write_jsonl(out_path, ({**{k: r.get(k) for k in keep}, **g, "model": name, "mode": a.mode}
                               for r, g in zip(rows, gens)))
        hit = sum(g["hit_max"] for g in gens)
        print(f"{name}: {len(rows)} responses in {time.time() - t0:.0f}s ({hit} hit max_new_tokens) -> {out_path}")
        metadata.write_text(json.dumps({**settings, "output_digest": file_digest(out_path)}, indent=2),
                            encoding="utf-8")
        del model
        device.empty_cache()


if __name__ == "__main__":
    main()
