"""Stage 2: continual pre-training (next-token prediction) of Qwen2.5-0.5B.

    python -m train.cpt --config configs/cpt_main.yaml --data-root work/data --runs-root work/runs
    python -m train.cpt --config configs/cpt_main.yaml --benchmark 30      # tokens/s + time projection
    accelerate launch --num_processes 2 -m train.cpt --config ...           # several GPUs (DDP)

* Input: packed int32 blocks from data_prep.build_mixture (no padding, so every
  label is real; <|endoftext|> separators are trained, not masked).
* Two eval sets are reported separately: eval_ur_loss (A1 val, Urdu fluency) and
  eval_en_loss (held-out FineWeb-Edu, English forgetting). With
  eval_before_training the step-0 losses give the "before CPT" reference.
* Hardware settings (precision, optimizer, batch size, workers) default to `auto` and are
  resolved by train.device from the calibrated profile (--profile / $HW_PROFILE) or
  per-device defaults; the global batch stays fixed through gradient accumulation.
* Resumes automatically from the newest checkpoint in the run folder, so an interrupted
  run continues with the same command.
* Writes <run>/final (merged weights + tokenizer) and <run>/cpt_summary.json.
"""
import argparse
import json
import math
import os
import time

import torch
from datasets import load_from_disk
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                          TrainingArguments)
from transformers.trainer_utils import get_last_checkpoint

from train import device
from train.config import load_config


def collate(features):
    ids = torch.tensor([f["input_ids"] for f in features], dtype=torch.long)
    return {"input_ids": ids, "labels": ids.clone(), "attention_mask": torch.ones_like(ids)}


def save_final(model, final, cfg):
    """Save the finished model in bf16 (half the size of fp32; Qwen ships bf16) unless save_dtype says otherwise."""
    dtype = cfg.get("save_dtype", "bfloat16")
    if dtype and dtype != "float32":
        model = model.to(getattr(torch, dtype))
    model.save_pretrained(final, safe_serialization=True)


def cleanup_checkpoints(out_dir, cfg):
    """Delete checkpoint-* folders once final/ exists: each holds ~6 GB of optimizer state.
    The full log history is kept in <run>/trainer_state.json. Set delete_checkpoints: false to keep them."""
    import glob
    import shutil
    if not cfg.get("delete_checkpoints", True) or not os.path.exists(os.path.join(out_dir, "final", "config.json")):
        return
    for ck in glob.glob(os.path.join(out_dir, "checkpoint-*")):
        shutil.rmtree(ck, ignore_errors=True)
        print("deleted", ck)


class Throughput(TrainerCallback):
    """Logs training tokens/s and tokens seen; prints a time projection."""

    def __init__(self, tokens_per_step):
        self.tps = tokens_per_step
        self.t0 = None
        self.step0 = 0
        self.eval_time = 0.0
        self._e0 = None

    def on_train_begin(self, args, state, control, **kw):
        self.t0, self.step0 = time.time(), state.global_step

    def on_prediction_step(self, args, state, control, **kw):
        if self._e0 is None:
            self._e0 = time.time()

    def on_evaluate(self, args, state, control, metrics=None, **kw):
        if self._e0 is not None:
            self.eval_time += time.time() - self._e0
            self._e0 = None
        if metrics:
            for k in list(metrics):
                if k.endswith("_loss") and k.startswith("eval_"):
                    metrics[k.replace("_loss", "_ppl")] = math.exp(min(metrics[k], 20))

    def on_log(self, args, state, control, logs=None, **kw):
        if logs is None or self.t0 is None or "loss" not in logs:
            return
        steps = state.global_step - self.step0
        elapsed = max(1e-6, time.time() - self.t0 - self.eval_time)
        if steps > 0:
            extra = {"train_tokens_per_sec": round(steps * self.tps / elapsed, 1),
                     "tokens_seen_M": round(state.global_step * self.tps / 1e6, 2),
                     "eta_hours": round((state.max_steps - state.global_step) * elapsed / steps / 3600, 2)}
            logs.update(extra)  # seen by later callbacks (TensorBoard/W&B): this one runs first
            if state.log_history:  # Trainer stored a copy before calling callbacks
                state.log_history[-1].update(extra)


def build_model(cfg, tok):
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name_or_path"], torch_dtype=torch.float32,
                                                 attn_implementation=cfg.get("attn_implementation", "sdpa"))
    model.config.use_cache = False
    if cfg["method"] == "lora":
        from peft import LoraConfig, get_peft_model
        lc = cfg["lora"]
        model = get_peft_model(model, LoraConfig(
            r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
            target_modules=lc["target_modules"], task_type="CAUSAL_LM"))
        if cfg.get("gradient_checkpointing"):
            model.enable_input_require_grads()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_train / 1e6:.1f}M / {n_all / 1e6:.1f}M ({cfg['method']})")
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    p.add_argument("--benchmark", type=int, default=0, help="run N steps only and report throughput")
    p.add_argument("--profile", default=None, help="hardware profile from train.calibrate (default: $HW_PROFILE)")
    a = p.parse_args()
    cfg, hw_sources = device.resolve(load_config(a.config, a.set), "cpt", device.load_profile(a.profile))
    done = os.path.join(a.runs_root, cfg['run_name'], 'final', 'config.json')
    # finished and checkpoints cleaned up -> nothing to resume; skip instead of silently retraining
    if (not a.benchmark and os.path.exists(done) and not cfg.get('retrain', False)
            and get_last_checkpoint(os.path.dirname(os.path.dirname(done))) is None):
        print(f"{cfg['run_name']} is already finished ({os.path.dirname(done)}); skipping. "
              "Add --set retrain=true to train it again from scratch.")
        return

    world = int(os.environ.get("WORLD_SIZE", 1))
    train = load_from_disk(os.path.join(a.data_root, cfg["train_dir"]))
    seq_len = len(train[0]["input_ids"])
    per_step = cfg["per_device_batch_size"] * seq_len * world
    accum = max(1, round(cfg["tokens_per_step"] / per_step))
    tokens_per_step = accum * per_step
    evals = {}
    for name, d in (cfg.get("eval_dirs") or {}).items():
        ds = load_from_disk(os.path.join(a.data_root, d))
        evals[name] = ds.select(range(min(len(ds), cfg.get("eval_max_blocks", len(ds)))))

    out_dir = os.path.join(a.runs_root, cfg["run_name"] + ("-benchmark" if a.benchmark else ""))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "resolved_config.json"), "w") as f:
        json.dump({**cfg, "grad_accum": accum, "tokens_per_step": tokens_per_step, "world_size": world,
                   "train_blocks": len(train), "seq_len": seq_len, "hardware_sources": hw_sources,
                   "device": device.describe()}, f, indent=2)
    print(f"device {device.name()} | precision {cfg['precision']} | optim {cfg['optim']} | "
          f"batch {cfg['per_device_batch_size']} x accum {accum} | workers {cfg['dataloader_num_workers']}")

    tok = AutoTokenizer.from_pretrained(cfg["model_name_or_path"])
    model = build_model(cfg, tok)
    bf16, fp16 = device.precision_flags(cfg["precision"])
    # Integer warmup steps work on transformers 4.x and 5.x (5.x dropped warmup_ratio).
    total_steps = a.benchmark or cfg.get("max_steps", -1)
    if total_steps <= 0:
        total_steps = math.ceil(len(train) / (cfg["per_device_batch_size"] * world * accum))
    warmup_steps = max(1, round(cfg.get("warmup_ratio", 0.02) * total_steps))
    sched_kwargs = {}
    sched = cfg.get("lr_scheduler", "cosine")
    if sched == "cosine" and cfg.get("min_lr_ratio"):
        sched, sched_kwargs = "cosine_with_min_lr", {"min_lr_rate": cfg["min_lr_ratio"]}

    args = TrainingArguments(
        output_dir=out_dir, run_name=cfg["run_name"], seed=cfg.get("seed", 42),
        per_device_train_batch_size=cfg["per_device_batch_size"],
        per_device_eval_batch_size=cfg["per_device_batch_size"],
        gradient_accumulation_steps=accum, num_train_epochs=1,
        max_steps=a.benchmark if a.benchmark else cfg.get("max_steps", -1),  # -1 = one full epoch
        learning_rate=float(cfg["learning_rate"]), lr_scheduler_type=sched, lr_scheduler_kwargs=sched_kwargs,
        warmup_steps=warmup_steps, weight_decay=cfg.get("weight_decay", 0.0),
        max_grad_norm=cfg.get("max_grad_norm", 1.0), optim=cfg.get("optim", "adamw_torch"),
        bf16=bf16, fp16=fp16,
        gradient_checkpointing=cfg.get("gradient_checkpointing", False),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1 if a.benchmark else cfg.get("logging_steps", 10),
        eval_strategy="no" if (a.benchmark or not evals) else "steps", eval_steps=cfg.get("eval_steps", 50),
        save_strategy="no" if a.benchmark else "steps", save_steps=cfg.get("save_steps", 50),
        save_total_limit=cfg.get("save_total_limit", 2),
        report_to="none" if a.benchmark else cfg.get("report_to", "tensorboard"),
        dataloader_num_workers=cfg["dataloader_num_workers"],
        ddp_find_unused_parameters=False if world > 1 else None,
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=evals or None,
                      data_collator=collate, processing_class=tok,
                      callbacks=[Throughput(tokens_per_step)])
    cbs = trainer.callback_handler.callbacks  # run Throughput before the logging integrations
    cbs.insert(0, cbs.pop(next(i for i, c in enumerate(cbs) if isinstance(c, Throughput))))

    summary = {"run_name": cfg["run_name"], "tokens_per_step": tokens_per_step, "grad_accum": accum,
               "train_tokens": len(train) * seq_len, "precision": "bf16" if bf16 else "fp16" if fp16 else "fp32",
               "device": device.name(), "optim": cfg["optim"], "per_device_batch_size": cfg["per_device_batch_size"],
               "world_size": world, "engine": "torch"}
    last = get_last_checkpoint(out_dir) if not a.benchmark else None
    summary_path = os.path.join(out_dir, "cpt_summary.json")
    if evals and cfg.get("eval_before_training", True) and not a.benchmark:
        if last is None:
            summary["before"] = trainer.evaluate()
            print("before CPT:", summary["before"])
            if trainer.is_world_process_zero():  # persist now so a resumed run keeps it
                with open(summary_path, "w") as f:
                    json.dump(summary, f, indent=2, default=str)
        elif os.path.exists(summary_path):
            summary["before"] = json.load(open(summary_path)).get("before")
            summary["resumed_from"] = last

    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=last)
    summary["train_runtime_hours"] = round((time.time() - t0) / 3600, 3)
    summary["train_metrics"] = result.metrics
    if trainer.is_world_process_zero() and not a.benchmark:   # full log history for plot_curves
        trainer.state.save_to_json(os.path.join(out_dir, "trainer_state.json"))

    if a.benchmark:
        logs = [x for x in trainer.state.log_history if "train_tokens_per_sec" in x]
        tps = logs[-1]["train_tokens_per_sec"] if logs else float("nan")
        summary["benchmark"] = {
            "tokens_per_sec": tps, "steps": a.benchmark, "peak_mem_gb": device.peak_memory_gb(),
            "projected_hours": {f"{b}M": round(b * 1e6 / tps / 3600, 2) for b in (5, 10, 30, 50, 100)},
        }
        print(json.dumps(summary["benchmark"], indent=2))
    else:
        if evals:
            summary["after"] = trainer.evaluate()
            print("after CPT:", summary["after"])
        final = os.path.join(out_dir, "final")
        model_to_save = trainer.model
        if cfg["method"] == "lora":
            model_to_save = model_to_save.merge_and_unload()
        if trainer.is_world_process_zero():
            save_final(model_to_save, final, cfg)
            tok.save_pretrained(final)
            if cfg.get("push_to_hub") and cfg.get("hub_model_id"):
                model_to_save.push_to_hub(cfg["hub_model_id"], private=True)
                tok.push_to_hub(cfg["hub_model_id"], private=True)
                summary["hub_model_id"] = cfg["hub_model_id"]

    if trainer.is_world_process_zero():
        with open(os.path.join(out_dir, "cpt_summary.json"), "w") as f:
            json.dump(summary, f, indent=2, default=str)
        if not a.benchmark:
            cleanup_checkpoints(out_dir, cfg)


if __name__ == "__main__":
    main()
