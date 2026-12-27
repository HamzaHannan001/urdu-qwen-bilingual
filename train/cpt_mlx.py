"""Stage 2 on Apple silicon with MLX: the same CPT run as train.cpt, on Apple's native ML framework.

    python -m train.cpt_mlx --config configs/cpt_main.yaml --data-root work/data --runs-root work/runs
    python -m train.cpt_mlx --config configs/cpt_main.yaml --data-root work/data --runs-root work/runs --benchmark 10

STATUS: written against mlx / mlx-lm but not yet run on a Mac (see docs/TRACKER.md). run.py
uses it only when train.calibrate measured it to be clearly faster than PyTorch, and falls
back to train.cpt if it fails.

Same inputs and outputs as train.cpt, so the rest of the pipeline does not care which engine ran:
* reads the config (tokens_per_step, learning rate, cosine-to-min schedule, warmup, weight
  decay, clipping, seed, eval/save steps) and the packed Arrow mixtures;
* reports eval_ur_loss / eval_en_loss (+ _ppl) before, during and after training;
* writes <run>/final (Hugging Face safetensors in bf16, config, tokenizer), cpt_summary.json,
  resolved_config.json and trainer_state.json (log history for train.plot_curves);
* resumes from <run>/checkpoint-<step> (weights, optimizer state, log history).

Differences from train.cpt: full fine-tuning only (no LoRA), fp32 weights, no gradient
checkpointing, and AdamW weight decay applies to every parameter (Trainer skips biases and
norms). State these in the report if this engine is used.
"""
import argparse
import glob
import json
import math
import os
import shutil
import time

from train.config import load_config
from train.run_state import prepare_run


def require_mlx():
    try:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten, tree_map, tree_unflatten
        from mlx_lm import load
    except ImportError as e:
        raise SystemExit(f"MLX engine needs Apple silicon with `pip install mlx mlx-lm` ({e})")
    return mx, nn, optim, tree_flatten, tree_map, tree_unflatten, load


def load_blocks(path, limit=None):
    import numpy as np
    from datasets import load_from_disk
    ds = load_from_disk(path)
    if limit:
        ds = ds.select(range(min(len(ds), limit)))
    return np.asarray(ds.with_format("numpy")["input_ids"], dtype=np.int32)


def peak_memory_gb(mx):
    for fn in (getattr(mx, "get_peak_memory", None), getattr(getattr(mx, "metal", None), "get_peak_memory", None)):
        if fn:
            try:
                return round(fn() / 1e9, 2)
            except Exception:
                pass
    return None


def checkpoint_due(step: int, total: int, interval: int, *, keep_final: bool) -> bool:
    """Retained final checkpoints let a later max_steps increase resume exactly."""
    return keep_final if step == total else step % interval == 0


def batch_slices(blocks: int, batch_size: int):
    """Weight each microbatch by its fraction of this step's fixed-length blocks."""
    for start in range(0, blocks, batch_size):
        stop = min(start + batch_size, blocks)
        yield slice(start, stop), (stop - start) / blocks


def main():
    import numpy as np

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--benchmark", type=int, default=0)
    p.add_argument("--profile", default=None, help="hardware profile (only per_device_batch_size is used)")
    a = p.parse_args()
    mx, nn, optim, tree_flatten, tree_map, tree_unflatten, mlx_load = require_mlx()

    cfg = load_config(a.config, a.set)
    if cfg.get("method", "full") != "full":
        raise SystemExit("train.cpt_mlx supports full fine-tuning only; use train.cpt for LoRA")
    bs = cfg.get("per_device_batch_size", "auto")
    if bs == "auto":
        from train import device
        prof = device.load_profile(a.profile).get("cpt", {})
        bs = prof.get("per_device_batch_size", 4)
    bs = int(bs)

    out_dir = os.path.join(a.runs_root, cfg["run_name"] + ("-benchmark" if a.benchmark else ""))
    final_dir = os.path.join(out_dir, "final")
    cfg.update(per_device_batch_size=bs, precision="fp32")
    if not a.benchmark and not prepare_run(out_dir, cfg, a.data_root, stage="cpt", engine="mlx"):
        return
    os.makedirs(out_dir, exist_ok=True)

    train = load_blocks(os.path.join(a.data_root, cfg["train_dir"]))
    seq_len = train.shape[1]
    accum = max(1, round(cfg["tokens_per_step"] / (bs * seq_len)))
    tokens_per_step = accum * bs * seq_len
    evals = {k: load_blocks(os.path.join(a.data_root, d), cfg.get("eval_max_blocks"))
             for k, d in (cfg.get("eval_dirs") or {}).items()}
    total_steps = a.benchmark or cfg.get("max_steps", -1)
    steps_per_epoch = math.ceil(len(train) / (bs * accum))
    if total_steps <= 0:
        total_steps = steps_per_epoch
    elif total_steps > steps_per_epoch:
        raise SystemExit(f"Requested {total_steps} MLX steps but only {steps_per_epoch} fit in one epoch.")
    warmup = max(1, round(cfg.get("warmup_ratio", 0.02) * total_steps))
    lr = float(cfg["learning_rate"])
    min_lr = lr * cfg.get("min_lr_ratio", 0.0)

    with open(os.path.join(out_dir, "resolved_config.json"), "w") as f:
        json.dump({**cfg, "engine": "mlx", "per_device_batch_size": bs, "grad_accum": accum,
                   "tokens_per_step": tokens_per_step, "train_blocks": len(train), "seq_len": seq_len,
                   "total_steps": total_steps, "warmup_steps": warmup, "precision": "fp32"}, f, indent=2)
    print(f"mlx | batch {bs} x accum {accum} = {tokens_per_step} tokens/step | {total_steps} steps")

    model, _ = mlx_load(cfg["model_name_or_path"])
    model.update(tree_map(lambda x: x.astype(mx.float32), model.parameters()))
    model.train()

    schedule = optim.join_schedules(
        [optim.linear_schedule(lr / warmup, lr, warmup),
         optim.cosine_decay(lr, max(1, total_steps - warmup), min_lr)], [warmup])
    opt = optim.AdamW(learning_rate=schedule, betas=[0.9, 0.999], eps=1e-8,
                      weight_decay=cfg.get("weight_decay", 0.0))

    def loss_fn(m, x):
        logits = m(x[:, :-1]).astype(mx.float32)
        return nn.losses.cross_entropy(logits, x[:, 1:], reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    def evaluate():
        model.eval()
        res = {}
        for name, blocks in evals.items():
            tot, n = 0.0, 0
            for i in range(0, len(blocks), bs):
                x = mx.array(blocks[i:i + bs])
                logits = model(x[:, :-1]).astype(mx.float32)
                s = nn.losses.cross_entropy(logits, x[:, 1:], reduction="sum")
                tot += s.item()
                n += x.shape[0] * (x.shape[1] - 1)
            res[f"eval_{name}_loss"] = tot / n
            res[f"eval_{name}_ppl"] = math.exp(min(tot / n, 20))
        model.train()
        return res

    # ---- resume ----------------------------------------------------------------------------------
    step, history = 0, []
    summary_path = os.path.join(out_dir, "cpt_summary.json")
    summary = {"run_name": cfg["run_name"], "engine": "mlx", "tokens_per_step": tokens_per_step, "grad_accum": accum,
               "per_device_batch_size": bs, "dataset_tokens": int(train.size), "precision": "fp32",
               "device": "mps:Apple silicon (mlx)", "world_size": 1}
    ckpts = sorted(glob.glob(os.path.join(out_dir, "checkpoint-*")), key=lambda d: int(d.rsplit("-", 1)[-1]))
    if ckpts and not a.benchmark:
        ck = ckpts[-1]
        model.load_weights(os.path.join(ck, "weights.safetensors"))
        opt.state = tree_unflatten(list(mx.load(os.path.join(ck, "optimizer.safetensors")).items()))
        state = json.load(open(os.path.join(ck, "state.json")))
        step, history = state["step"], state["log_history"]
        if os.path.exists(summary_path):
            summary["before"] = json.load(open(summary_path)).get("before")
        summary["resumed_from"] = ck
        print("resumed from", ck)
    elif evals and cfg.get("eval_before_training", True) and not a.benchmark:
        summary["before"] = evaluate()
        print("before CPT:", summary["before"])
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

    order = np.random.default_rng(cfg.get("seed", 42)).permutation(len(train))
    blocks_per_step = bs * accum

    def save_checkpoint():
        ck = os.path.join(out_dir, f"checkpoint-{step}")
        os.makedirs(ck, exist_ok=True)
        model.save_weights(os.path.join(ck, "weights.safetensors"))
        mx.save_safetensors(os.path.join(ck, "optimizer.safetensors"), dict(tree_flatten(opt.state)))
        with open(os.path.join(ck, "state.json"), "w") as f:
            json.dump({"step": step, "log_history": history}, f)
        for old in glob.glob(os.path.join(out_dir, "checkpoint-*")):
            if old != ck and int(old.rsplit("-", 1)[-1]) < step:
                shutil.rmtree(old, ignore_errors=True)   # keep only the newest (save_total_limit: 1)

    # ---- train -----------------------------------------------------------------------------------
    t0, step0, window_loss = time.time(), step, []
    log_every = 1 if a.benchmark else cfg.get("logging_steps", 10)
    t_start = time.time()
    eval_time = 0.0
    while step < total_steps:
        idx = order[step * blocks_per_step:(step + 1) * blocks_per_step]
        acc, step_loss = None, 0.0
        for span, weight in batch_slices(len(idx), bs):
            x = mx.array(train[idx[span]])
            loss, grads = loss_and_grad(model, x)
            weighted = tree_map(lambda g: g * weight, grads)
            acc = weighted if acc is None else tree_map(lambda g1, g2: g1 + g2, acc, weighted)
            mx.eval(acc, loss)
            step_loss += loss.item() * weight
        acc, grad_norm = optim.clip_grad_norm(acc, cfg.get("max_grad_norm", 1.0))
        opt.update(model, acc)
        mx.eval(model.parameters(), opt.state)
        step += 1
        window_loss.append(step_loss)

        if step % log_every == 0 or step == total_steps:
            elapsed = max(1e-6, time.time() - t_start - eval_time)
            seen = min(step * tokens_per_step, train.size)
            entry = {"step": step, "loss": float(np.mean(window_loss)), "grad_norm": float(grad_norm.item()),
                     "learning_rate": float(schedule(mx.array(step)).item()),
                     "train_tokens_per_sec": round((seen - step0 * tokens_per_step) / elapsed, 1),
                     "tokens_seen_M": round(seen / 1e6, 2)}
            history.append(entry)
            window_loss = []
            print(json.dumps(entry))
        if not a.benchmark and evals and step % cfg.get("eval_steps", 50) == 0 and step < total_steps:
            e0 = time.time()
            history.append({"step": step, **evaluate()})
            eval_time += time.time() - e0
            print(json.dumps(history[-1]))
        if not a.benchmark and checkpoint_due(step, total_steps, cfg.get("save_steps", 50),
                                              keep_final=not cfg.get("delete_checkpoints", True)):
            save_checkpoint()

    summary["train_tokens"] = min(step * tokens_per_step, int(train.size))
    summary["train_runtime_hours"] = round((time.time() - t0) / 3600, 3)
    logs = [h for h in history if "train_tokens_per_sec" in h]
    if a.benchmark:
        tps = logs[-1]["train_tokens_per_sec"] if logs else float("nan")
        summary["benchmark"] = {"tokens_per_sec": tps, "steps": a.benchmark, "peak_mem_gb": peak_memory_gb(mx),
                                "projected_hours": {f"{b}M": round(b * 1e6 / tps / 3600, 2) for b in (5, 10, 30, 50, 100)}}
        print(json.dumps(summary["benchmark"], indent=2))
    else:
        if evals:
            summary["after"] = evaluate()
            print("after CPT:", summary["after"])
        save_hf(model, cfg["model_name_or_path"], final_dir, mx, tree_flatten, cfg.get("save_dtype", "bfloat16"))
        with open(os.path.join(out_dir, "trainer_state.json"), "w") as f:
            json.dump({"global_step": step, "log_history": history}, f, indent=2)
        if cfg.get("delete_checkpoints", True):
            for ck in glob.glob(os.path.join(out_dir, "checkpoint-*")):
                shutil.rmtree(ck, ignore_errors=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)


def save_hf(model, source, final_dir, mx, tree_flatten, dtype="bfloat16"):
    """Hugging Face layout: MLX's Qwen2 parameter names match transformers', and the tied
    lm_head is absent in both, so the weights load with AutoModelForCausalLM unchanged."""
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    os.makedirs(final_dir, exist_ok=True)
    target = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}[dtype]
    weights = {k: v.astype(target) for k, v in tree_flatten(model.parameters())}
    mx.save_safetensors(os.path.join(final_dir, "model.safetensors"), weights, metadata={"format": "pt"})
    conf = AutoConfig.from_pretrained(source)
    conf.torch_dtype = dtype
    conf.save_pretrained(final_dir)
    AutoTokenizer.from_pretrained(source).save_pretrained(final_dir)
    try:
        GenerationConfig.from_pretrained(source).save_pretrained(final_dir)
    except Exception:
        pass
    print("saved", final_dir)


if __name__ == "__main__":
    main()
