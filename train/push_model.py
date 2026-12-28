"""Push a trained model to the Hugging Face Hub with a generated model card.

    python -m train.push_model --run work/runs/sft-on-cpt --repo <user>/qwen2.5-0.5b-urdu-chat --kind sft \
        --results work/results
    python -m train.push_model --run work/runs/cpt-u75-30M --repo <user>/qwen2.5-0.5b-urdu-cpt --kind cpt

The card is built from <run>/resolved_config.json, <run>/{cpt,sft}_summary.json and, when given,
results/report_tables.md, so its numbers are the ones in the report. Review README.md in
<run>/final before pushing publicly (the repo is private unless you pass --public).
"""
import argparse
import json
import os
from pathlib import Path

from data_prep.common import SYSTEM_PROMPT
from train.run_state import require_export

CARD = """---
language: [ur, en]
license: apache-2.0
base_model: {base}
library_name: transformers
pipeline_tag: text-generation
tags: [urdu, bilingual, qwen2, {kind_tag}]
---

# {title}

{blurb}

Part of the CS 417 project *Adapting Qwen2.5-0.5B into a bilingual Urdu–English assistant*:
continual pre-training (CPT) on cleaned Urdu text with an English replay buffer, then supervised
fine-tuning (SFT) on bilingual instruction data.

## Training

| | |
|---|---|
{hp_rows}

## Data

{data}

## Evaluation

{eval}

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{repo}")
model = AutoModelForCausalLM.from_pretrained("{repo}")
{usage}
```

## Limitations

A 0.5B-parameter model: it hallucinates facts, especially about less-documented Pakistani topics,
can drift into English or repeat itself on long outputs, and its Urdu reflects the news-heavy
pre-training corpus. Not for medical, legal, religious or other high-stakes advice. Training data
came from public web/news sources and may carry their biases.
"""

USAGE_SFT = f"""msgs = [{{"role": "system", "content": {SYSTEM_PROMPT!r}}},
        {{"role": "user", "content": "پاکستان کا قومی پھول کون سا ہے؟"}}]
inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**inputs, max_new_tokens=256, repetition_penalty=1.1, do_sample=False)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))"""
USAGE_CPT = """ids = tok("لاہور پاکستان کا", return_tensors="pt")
print(tok.decode(model.generate(**ids, max_new_tokens=60)[0]))"""


def sft_counts(run: Path, cfg: dict, hp: dict) -> None:
    """Distinguish the shuffled pool from the prefix actually trained."""
    state_path = run / "trainer_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    window_path = run / "training_window.json"
    if not window_path.exists():
        if state.get("global_step", 0) < state.get("max_steps", 0):
            raise ValueError("Partial SFT export needs training_window.json for accurate counts")
        return
    window = json.loads(window_path.read_text())
    pool, steps = window["original_pool"], window["updates"]
    scheduled, seen = window["scheduled_updates"], window["examples"]
    if (any(type(n) is not int or n <= 0 for n in (pool, steps, scheduled, seen))
            or window["run"] != cfg["run_name"] or pool != cfg["train_examples"]
            or scheduled != cfg["total_steps"] or steps > scheduled
            or (steps, scheduled) != (state.get("global_step"), state.get("max_steps"))
            or seen != min(pool, steps * cfg["examples_per_step"])):
        raise ValueError("Training window disagrees with the SFT configuration or trainer state")
    hp.pop("num_train_epochs", None)
    hp.update(training_pool=pool, train_examples=seen, completed_updates=steps, scheduled_updates=scheduled)
    if "activation_checkpointing_from_update" in window:
        hp["activation_checkpointing_from_update"] = window["activation_checkpointing_from_update"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder containing final/")
    p.add_argument("--repo", required=True)
    p.add_argument("--kind", choices=["cpt", "sft"], required=True)
    p.add_argument("--results", help="results folder with report_tables.md")
    p.add_argument("--public", action="store_true")
    p.add_argument("--card-only", action="store_true", help="write README.md, do not upload")
    a = p.parse_args()
    if not a.card_only:
        require_export(Path(a.run), a.kind)
    cfg = json.load(open(os.path.join(a.run, "resolved_config.json")))
    summ_path = os.path.join(a.run, f"{a.kind}_summary.json")
    summ = json.load(open(summ_path, encoding="utf-8")) if os.path.exists(summ_path) else {}
    keys = ["model_name_or_path", "method", "learning_rate", "lr_scheduler", "warmup_steps", "weight_decay",
            "num_train_epochs", "examples_per_step", "tokens_per_step", "max_length", "seq_len", "train_tokens",
            "train_examples", "seed"]
    hp = {k: cfg.get(k, summ.get(k)) for k in keys if cfg.get(k, summ.get(k)) is not None}
    hp["precision"], hp["hardware"] = summ.get("precision"), summ.get("device")
    runtime = "resume_runtime_hours" if summ.get("resumed_from") else "train_runtime_hours"
    hp[runtime] = summ.get("train_runtime_hours")
    if a.kind == "sft":
        sft_counts(Path(a.run), cfg, hp)
    source = hp.get("model_name_or_path")
    if source and (Path(source).is_dir() or source.startswith((".", "/", "~")) or "\\" in source):
        hp["model_name_or_path"] = "Local checkpoint"
    hp_rows = "\n".join(f"| {k} | {v} |" for k, v in hp.items() if v is not None)
    if a.kind == "cpt":
        title, kind_tag = "Qwen2.5-0.5B Urdu CPT", "continual-pretraining"
        blurb = "Base model after continual pre-training. Not instruction-tuned: use it for completion or as an SFT starting point."
        data = ("Packed 1,024-token blocks of cleaned, near-deduplicated Assignment 1 Urdu text "
                "mixed with FineWeb-Edu English replay. Mixture `" + Path(cfg.get("train_dir", "unknown")).name + "`.")
        b, af = summ.get("before") or {}, summ.get("after") or {}
        ev = ["| validation set | before CPT | after CPT |", "|---|---|---|"]
        for lang in ("ur", "en"):
            k = f"eval_{lang}_ppl"
            if k in b and k in af:
                ev.append(f"| {lang} perplexity | {b[k]:.2f} | {af[k]:.2f} |")
        usage = USAGE_CPT
    else:
        title, kind_tag = "Qwen2.5-0.5B Urdu–English chat", "sft"
        blurb = {"sft-on-cpt": "Bilingual chat model trained on the Urdu CPT checkpoint.",
                 "sft-on-base": "Direct-SFT control trained on the original Qwen base model."}.get(
                     cfg.get("run_name"), "Bilingual ChatML instruction-tuning experiment.")
        data = (f"{hp.get('train_examples', '?')} bilingual instruction–response conversations. "
                "Only assistant replies and their closing tokens contribute to the loss.")
        if cfg.get("run_name") in ("sft-on-cpt", "sft-on-base"):
            data += (" The source pool includes Aya, Bactrian-X, XL-Sum, Alpaca-cleaned, Dolly and No Robots. "
                     "Screening covered language, contact information, repetition and evaluation overlap.")
        ev = []
        usage = USAGE_SFT
    if a.results and os.path.exists(os.path.join(a.results, "report_tables.md")):
        ev.append("\nFull results (all compared models):\n\n" + open(os.path.join(a.results, "report_tables.md"),
                                                                     encoding="utf-8").read().split("\n", 2)[-1])
    card = CARD.format(base="Qwen/Qwen2.5-0.5B", kind_tag=kind_tag, title=title, blurb=blurb, hp_rows=hp_rows,
                       data=data, eval="\n".join(ev) or "See the project report.", repo=a.repo, usage=usage)
    # figures referenced by report_tables.md are not uploaded; drop image links from the card
    card = "\n".join(line for line in card.splitlines() if not line.startswith("!["))
    final = os.path.join(a.run, "final")
    with open(os.path.join(final, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)
    print(f"wrote {final}/README.md")
    if a.card_only:
        return
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.repo, private=True, exist_ok=True)
    if not a.public and not api.model_info(a.repo).private:
        raise SystemExit("Destination is already public. Check the repo or explicitly pass --public.")
    api.upload_folder(folder_path=final, repo_id=a.repo, commit_message=f"Upload {a.kind} model")
    if a.public and api.model_info(a.repo).private:
        api.update_repo_settings(a.repo, private=False)
    if api.model_info(a.repo).private != (not a.public):
        raise SystemExit("Upload completed but Hub visibility does not match the request.")
    print(f"pushed to https://huggingface.co/{a.repo} ({'public' if a.public else 'private'})")


if __name__ == "__main__":
    main()
