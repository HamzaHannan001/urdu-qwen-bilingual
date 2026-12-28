"""Stage 3: supervised fine-tuning (ChatML, loss on assistant tokens only).

    python -m train.sft --config configs/sft_on_cpt.yaml  --set model_name_or_path=work/runs/cpt-u75-30M/final
    python -m train.sft --config configs/sft_on_base.yaml       # RQ2 control: same data/HPs/seed, no CPT
    python -m train.sft --config configs/sft_on_cpt.yaml --benchmark 20

* Input: data/sft/{train,val}.jsonl from data_prep.build_sft ({"messages": [system, user, assistant, ...]}).
* Each conversation is rendered with the ChatML template; labels are -100 everywhere
  except assistant contents and their closing <|im_end|> (so the model learns to stop).
  `render_chatml` is checked against the tokenizer's own chat template in the tests.
* The global batch is fixed in *examples* (examples_per_step), so every machine and batch
  size uses the same optimisation recipe. Length-grouped sampling cuts padding.
* Hardware settings default to `auto` and are resolved by train.device, as in Stage 2.
* Validation loss is reported separately for Urdu and English (eval_ur_loss / eval_en_loss),
  before and after training (sft_summary.json), as in Stage 2.
* Saved model: <run>/final with generation_config.eos_token_id = [<|im_end|>, <|endoftext|>]
  and tokenizer.eos_token = <|im_end|> (the Qwen Instruct convention), plus a few sample replies.
"""
import argparse
import gc
import inspect
import json
import math
import os
import time

import torch
from datasets import Dataset
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from data_prep.common import SYSTEM_PROMPT, read_jsonl
from train import device
from train.config import load_config
from train.run_state import prepare_run
from train.cpt import Throughput, build_model, cleanup_checkpoints, save_final

IM_START, IM_END = "<|im_start|>", "<|im_end|>"

SAMPLE_PROMPTS = [
    "پاکستان کا دارالحکومت کون سا شہر ہے اور یہ کب دارالحکومت بنا؟",
    "صحت مند رہنے کے لیے تین مشورے دیں۔",
    "Explain in two sentences why the sky is blue.",
    "Translate into Urdu: Education is the key to progress.",
]


def render_chatml(messages):
    """ChatML text plus the character spans that carry loss (assistant content + <|im_end|>)."""
    text, spans = "", []
    for m in messages:
        text += f"{IM_START}{m['role']}\n"
        start = len(text)
        text += m["content"] + IM_END
        if m["role"] == "assistant":
            spans.append((start, len(text)))
        text += "\n"
    return text, spans


def encode_chat(messages, tok, max_len):
    """input_ids and labels for one conversation (labels -100 outside assistant spans)."""
    text, spans = render_chatml(messages)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, labels = enc["input_ids"], []
    for tid, (s, e) in zip(ids, enc["offset_mapping"]):
        inside = any(s >= a and e <= b for a, b in spans) and e > s
        labels.append(tid if inside else -100)
    return {"input_ids": ids[:max_len], "labels": labels[:max_len], "length": min(len(ids), max_len)}


def load_split(path, tok, max_len, num_proc):
    rows = list(read_jsonl(path))
    ds = Dataset.from_list([{"messages": r["messages"], "lang": r.get("lang", "?")} for r in rows])
    ds = ds.map(lambda r: encode_chat(r["messages"], tok, max_len), num_proc=num_proc,
                remove_columns=["messages"], desc=f"tokenize {os.path.basename(path)}")
    n0 = len(ds)
    ds = ds.filter(lambda r: any(x != -100 for x in r["labels"]))  # truncation removed every target
    if len(ds) < n0:
        print(f"{path}: dropped {n0 - len(ds)} rows with no assistant tokens after truncation")
    return ds


class PadCollator:
    def __init__(self, pad_id, multiple=8, *, assistant_logits_only: bool = False):
        self.pad_id, self.multiple = pad_id, multiple
        self.assistant_logits_only = assistant_logits_only

    def __call__(self, features):
        n = max(len(f["input_ids"]) for f in features)
        n = int(math.ceil(n / self.multiple) * self.multiple)
        ids = torch.full((len(features), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(features), n), -100, dtype=torch.long)
        mask = torch.zeros((len(features), n), dtype=torch.long)
        for i, f in enumerate(features):
            k = len(f["input_ids"])
            ids[i, :k] = torch.tensor(f["input_ids"])
            labels[i, :k] = torch.tensor(f["labels"])
            mask[i, :k] = 1
        batch = {"input_ids": ids, "labels": labels, "attention_mask": mask}
        if self.assistant_logits_only:
            # Qwen predicts target t from hidden state t-1. Keep the full context,
            # but project only positions that predict a supervised token in any row.
            targets = labels[:, 1:].ne(-100).any(dim=0).nonzero(as_tuple=True)[0] + 1
            # The model shifts labels left and ignores the final prediction.
            batch["labels"] = torch.cat((labels.new_full((len(features), 1), -100), labels[:, targets]), dim=1)
            batch["logits_to_keep"] = torch.cat((targets - 1, targets.new_tensor([n - 1])))
        return batch


def length_grouping_kwargs():
    """transformers 4.x: group_by_length=True; 5.x: train_sampling_strategy='group_by_length'."""
    params = inspect.signature(TrainingArguments).parameters
    if "train_sampling_strategy" in params:
        return {"train_sampling_strategy": "group_by_length", "length_column_name": "length"}
    return {"group_by_length": True, "length_column_name": "length"}


class TrainingWindow(TrainerCallback):
    """Stop at an update boundary without shortening the scheduler or reshuffling the pool."""

    def __init__(self, cfg: dict, scheduled: int):
        self.scheduled = scheduled
        self.stop = cfg.get("stop_after_updates")
        self.start = cfg.get("checkpointing_from_update")
        self.clear_cache = cfg.get("clear_mps_cache", False)
        for value in (self.stop, self.start):
            if value is not None and (type(value) is not int or not 1 <= value <= scheduled):
                raise ValueError(f"Update must be between 1 and {scheduled}")
        if self.start and (cfg.get("gradient_checkpointing") or self.start > (self.stop or scheduled)):
            raise ValueError("Delayed checkpointing requires an initially disabled, reachable update")
        if self.stop and (cfg.get("num_train_epochs") != 1 or cfg.get("max_steps", -1) > 0):
            raise ValueError("stop_after_updates requires a one-epoch schedule without max_steps")
        self.activated = False

    def on_train_begin(self, args, state, control, **kwargs):
        if state.max_steps != self.scheduled or state.global_step >= (self.stop or self.scheduled):
            raise ValueError("Unexpected SFT schedule or checkpoint already at the requested boundary")

    def on_step_begin(self, args, state, control, model, **kwargs):
        if self.start and not self.activated and state.global_step + 1 >= self.start:
            if hasattr(model, "activation_checkpointing_enable"):
                model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            else:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.activated = True

    def on_step_end(self, args, state, control, **kwargs):
        if self.clear_cache and args.device.type == "mps":
            if state.global_step % 5 == 0:
                gc.collect()
            torch.mps.synchronize()
            torch.mps.empty_cache()
        if state.global_step == self.stop:
            control.should_training_stop = control.should_save = True
            control.should_evaluate = args.do_eval
        return control


def chat_generation_config(model, tok):
    im_end = tok.convert_tokens_to_ids(IM_END)
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    gc = model.generation_config
    gc.eos_token_id = [im_end, eot]
    gc.pad_token_id = eot
    gc.do_sample, gc.repetition_penalty = False, 1.1
    for k in ("temperature", "top_p", "top_k"):  # greedy defaults; avoids "unused flag" warnings
        if hasattr(gc, k):
            setattr(gc, k, None)
    return gc


@torch.no_grad()
def sample_replies(model, tok, max_new_tokens):
    model.eval()
    use_cache = model.config.use_cache
    model.config.use_cache = True
    out = []
    for p in SAMPLE_PROMPTS:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}]
        text = render_chatml(msgs)[0] + f"{IM_START}assistant\n"
        ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        gen = model.generate(**ids, max_new_tokens=max_new_tokens, generation_config=model.generation_config)
        out.append({"prompt": p, "reply": tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)})
    model.config.use_cache = use_cache
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    p.add_argument("--benchmark", type=int, default=0, help="run N steps only and report throughput")
    p.add_argument("--profile", default=None, help="hardware profile from train.calibrate (default: $HW_PROFILE)")
    a = p.parse_args()
    cfg, hw_sources = device.resolve(load_config(a.config, a.set), "sft", device.load_profile(a.profile))
    if not cfg.get("model_name_or_path"):
        p.error("Supply the starting checkpoint with --set model_name_or_path=PATH")
    out_dir = os.path.join(a.runs_root, cfg["run_name"] + ("-benchmark" if a.benchmark else ""))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if not a.benchmark and not prepare_run(out_dir, cfg, a.data_root, stage="sft", engine="torch", world_size=world):
        return
    tok = AutoTokenizer.from_pretrained(cfg["model_name_or_path"])
    max_len = cfg["max_length"]
    nproc = cfg.get("num_proc") or None
    sft_dir = os.path.join(a.data_root, cfg["sft_dir"])
    train = load_split(os.path.join(sft_dir, "train.jsonl"), tok, max_len, nproc)
    if cfg.get("max_train_examples"):
        train = train.shuffle(seed=cfg.get("seed", 42)).select(range(min(len(train), cfg["max_train_examples"])))
    val = load_split(os.path.join(sft_dir, "val.jsonl"), tok, max_len, nproc)
    cap = cfg.get("eval_max_examples", len(val))
    evals = {}
    for lang in ("ur", "en"):
        part = val.filter(lambda r: r["lang"] == lang)
        if len(part):
            evals[lang] = part.select(range(min(len(part), cap)))

    bs = cfg["per_device_batch_size"]
    accum = max(1, round(cfg["examples_per_step"] / (bs * world)))
    examples_per_step = accum * bs * world
    mean_len = sum(train["length"]) / len(train)
    target_tokens = sum(sum(x != -100 for x in r) for r in train["labels"])
    total_steps = a.benchmark or cfg.get("max_steps", -1)
    if total_steps <= 0:
        total_steps = math.ceil(len(train) * cfg.get("num_train_epochs", 2) / examples_per_step)
    warmup_steps = max(1, round(cfg.get("warmup_ratio", 0.03) * total_steps))
    window = None
    if not a.benchmark and any(cfg.get(k) is not None for k in
                               ("stop_after_updates", "checkpointing_from_update", "clear_mps_cache")):
        window = TrainingWindow(cfg, total_steps)
        if window.stop and len(train) != cfg.get("max_train_examples"):
            raise ValueError("The SFT pool does not match max_train_examples")
        if window.stop and world != 1:
            raise ValueError("Partial-epoch example counts require single-process training")

    os.makedirs(out_dir, exist_ok=True)
    data_stats = {"train_examples": len(train), "val_examples": {k: len(v) for k, v in evals.items()},
                  "mean_tokens": round(mean_len, 1), "max_tokens": max(train["length"]),
                  "assistant_tokens": int(target_tokens), "assistant_token_share": round(target_tokens / sum(train["length"]), 3)}
    with open(os.path.join(out_dir, "resolved_config.json"), "w") as f:
        json.dump({**cfg, "grad_accum": accum, "examples_per_step": examples_per_step, "world_size": world,
                   "total_steps": total_steps, "warmup_steps": warmup_steps, **data_stats,
                   "hardware_sources": hw_sources, "device": device.describe()}, f, indent=2)
    print(json.dumps(data_stats, indent=2))
    print(f"device {device.name()} | precision {cfg['precision']} | optim {cfg['optim']} | "
          f"batch {bs} x accum {accum} | workers {cfg['dataloader_num_workers']}")

    model = build_model(cfg, tok)
    bf16, fp16 = device.precision_flags(cfg["precision"])
    neftune = cfg.get("neftune_noise_alpha")
    args = TrainingArguments(
        output_dir=out_dir, run_name=cfg["run_name"], seed=cfg.get("seed", 42),
        per_device_train_batch_size=bs, per_device_eval_batch_size=cfg.get("per_device_eval_batch_size", bs),
        gradient_accumulation_steps=accum, num_train_epochs=cfg.get("num_train_epochs", 2),
        max_steps=a.benchmark if a.benchmark else cfg.get("max_steps", -1),
        learning_rate=float(cfg["learning_rate"]), lr_scheduler_type=cfg.get("lr_scheduler", "cosine"),
        warmup_steps=warmup_steps, weight_decay=cfg.get("weight_decay", 0.0),
        max_grad_norm=cfg.get("max_grad_norm", 1.0), optim=cfg.get("optim", "adamw_torch"),
        bf16=bf16, fp16=fp16, neftune_noise_alpha=float(neftune) if neftune else None,
        gradient_checkpointing=cfg.get("gradient_checkpointing", False),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1 if a.benchmark else cfg.get("logging_steps", 10),
        eval_strategy="no" if (a.benchmark or not evals) else "steps", eval_steps=cfg.get("eval_steps", 100),
        save_strategy="no" if a.benchmark else "steps", save_steps=cfg.get("save_steps", 100),
        save_total_limit=cfg.get("save_total_limit", 2),
        report_to="none" if a.benchmark else cfg.get("report_to", "tensorboard"),
        dataloader_num_workers=cfg["dataloader_num_workers"],
        ddp_find_unused_parameters=False if world > 1 else None,
        remove_unused_columns=False, **(length_grouping_kwargs() if cfg.get("group_by_length", True) else {}),
    )
    keep = ["input_ids", "labels", "length"]
    trainer = Trainer(model=model, args=args, train_dataset=train.select_columns(keep),
                      eval_dataset={k: v.select_columns(keep) for k, v in evals.items()} or None,
                      data_collator=PadCollator(tok.convert_tokens_to_ids("<|endoftext|>"),
                                                assistant_logits_only=cfg.get("assistant_logits_only", False)),
                      processing_class=tok,
                      callbacks=[Throughput(round(examples_per_step * mean_len))])  # approx. tokens/step
    cbs = trainer.callback_handler.callbacks
    cbs.insert(0, cbs.pop(next(i for i, c in enumerate(cbs) if isinstance(c, Throughput))))
    if window:
        trainer.add_callback(window)

    summary = {"run_name": cfg["run_name"], "model_name_or_path": cfg["model_name_or_path"],
               "examples_per_step": examples_per_step, "grad_accum": accum, **data_stats,
               "precision": "bf16" if bf16 else "fp16" if fp16 else "fp32",
               "device": device.name(), "optim": cfg["optim"], "per_device_batch_size": bs, "world_size": world}
    summary_path = os.path.join(out_dir, "sft_summary.json")
    last = get_last_checkpoint(out_dir) if not a.benchmark else None
    if evals and cfg.get("eval_before_training", True) and not a.benchmark:
        if last is None:
            summary["before"] = trainer.evaluate()
            print("before SFT:", summary["before"])
            if trainer.is_world_process_zero():
                with open(summary_path, "w") as f:
                    json.dump(summary, f, indent=2, default=str)
        elif os.path.exists(summary_path):
            summary["before"] = json.load(open(summary_path)).get("before")
            summary["resumed_from"] = last
            if window:
                # Recreate the initial evaluation loaders before sampling the shuffled epoch.
                trainer.evaluate()

    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=last)
    if window and trainer.state.global_step != (window.stop or total_steps):
        raise RuntimeError("SFT ended outside the requested training window")
    if window and window.stop:
        record = dict(run=cfg["run_name"], original_pool=len(train), scheduled_updates=total_steps,
                      updates=trainer.state.global_step, examples=min(len(train), window.stop * examples_per_step))
        if window.start:
            record["activation_checkpointing_from_update"] = window.start
        with open(os.path.join(out_dir, "training_window.json"), "w") as f:
            json.dump(record, f, indent=2)
    summary["train_runtime_hours"] = round((time.time() - t0) / 3600, 3)
    summary["train_metrics"] = result.metrics
    if trainer.is_world_process_zero() and not a.benchmark:   # full log history for plot_curves
        trainer.state.save_to_json(os.path.join(out_dir, "trainer_state.json"))

    if a.benchmark:
        logs = [x for x in trainer.state.log_history if "train_tokens_per_sec" in x]
        tps = logs[-1]["train_tokens_per_sec"] if logs else float("nan")
        sec_per_step = examples_per_step * mean_len / tps
        summary["benchmark"] = {
            "approx_tokens_per_sec": tps, "sec_per_step": round(sec_per_step, 2),
            "steps_per_epoch": math.ceil(len(train) / examples_per_step),
            "hours_per_epoch": round(math.ceil(len(train) / examples_per_step) * sec_per_step / 3600, 2),
            "peak_mem_gb": device.peak_memory_gb(),
        }
        print(json.dumps(summary["benchmark"], indent=2))
    else:
        if evals:
            summary["after"] = trainer.evaluate()
            print("after SFT:", summary["after"])
        model_to_save = trainer.model
        if cfg["method"] == "lora":
            model_to_save = model_to_save.merge_and_unload()
        if trainer.is_world_process_zero():
            chat_generation_config(model_to_save, tok)
            summary["samples"] = sample_replies(model_to_save, tok, cfg.get("sample_max_new_tokens", 128))
            for s in summary["samples"]:
                print(f"\n>>> {s['prompt']}\n{s['reply']}")
            final = os.path.join(out_dir, "final")
            model_to_save.config.use_cache = True
            save_final(model_to_save, final, cfg)
            tok.eos_token = IM_END  # chat models stop at <|im_end|> (pad stays <|endoftext|>)
            tok.save_pretrained(final)
            if cfg.get("push_to_hub") and cfg.get("hub_model_id"):
                model_to_save.push_to_hub(cfg["hub_model_id"], private=True)
                tok.push_to_hub(cfg["hub_model_id"], private=True)
                summary["hub_model_id"] = cfg["hub_model_id"]

    if trainer.is_world_process_zero():
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str, ensure_ascii=False)
        if not a.benchmark:
            cleanup_checkpoints(out_dir, cfg)


if __name__ == "__main__":
    main()
