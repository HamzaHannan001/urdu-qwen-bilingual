"""Measure training speed on this machine and save the fastest settings as a hardware profile.

    python -m train.calibrate --data-root work/data --out work/hw_profile.json
    python -m train.calibrate ... --stages cpt --batch-sizes 1 2 4 --steps 6 --model <tiny model>   # tests

For each stage (cpt, sft) it runs short benchmarks of train.cpt / train.sft at increasing
per-device batch sizes, each in its own process (an out-of-memory run cannot take the
calibration down), and keeps the fastest. On Apple silicon with `mlx-lm` installed it also
benchmarks the MLX CPT engine (train.cpt_mlx) and selects it only if it is at least
--mlx-margin times faster than PyTorch. Training scripts read the profile through
--profile or $HW_PROFILE; keys set explicitly in a config still win.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

from train import device

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGES = {
    # stage: (module, config, summary file, throughput key, batch override builder)
    "cpt": ("train.cpt", "configs/cpt_main.yaml", "cpt_summary.json", "tokens_per_sec",
            lambda bs, seq: [f"per_device_batch_size={bs}", f"tokens_per_step={bs * seq * 2}"]),
    "sft": ("train.sft", "configs/sft_on_base.yaml", "sft_summary.json", "approx_tokens_per_sec",
            lambda bs, seq: [f"per_device_batch_size={bs}", f"examples_per_step={bs * 2}",
                             "max_train_examples=2000", "num_proc=1"]),
}


def mlx_available():
    try:
        import mlx.core  # noqa: F401
        import mlx_lm  # noqa: F401
        return True
    except Exception:
        return False


def run_trial(module, config, data_root, runs_root, run_name, steps, overrides, summary_file, key, timeout):
    cmd = [sys.executable, "-m", module, "--config", config, "--data-root", data_root, "--runs-root", runs_root,
           "--benchmark", str(steps), "--set", f"run_name={run_name}", "report_to=none", *overrides]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout,
                              env={**os.environ, "HW_PROFILE": ""})
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout}s"}
    path = os.path.join(runs_root, f"{run_name}-benchmark", summary_file)
    if proc.returncode != 0 or not os.path.exists(path):
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        oom = any(s in (proc.stderr or "") for s in ("out of memory", "OutOfMemory", "MPS backend out of memory"))
        return {"ok": False, "error": "out of memory" if oom else " | ".join(tail)[-300:]}
    bench = json.load(open(path, encoding="utf-8")).get("benchmark", {})
    tps = bench.get(key)
    if not tps or tps != tps:   # missing or NaN
        return {"ok": False, "error": "no throughput logged"}
    return {"ok": True, "tokens_per_sec": tps, "peak_mem_gb": bench.get("peak_mem_gb"),
            "wall_seconds": round(time.time() - t0, 1)}


def seq_len_of(data_root, train_dir):
    from datasets import load_from_disk
    return len(load_from_disk(os.path.join(data_root, train_dir))[0]["input_ids"])


def calibrate_stage(stage, a, runs_root, extra):
    module, config, summary_file, key, batch_args = STAGES[stage]
    if stage == "cpt":
        from train.config import load_config
        train_dir = load_config(os.path.join(ROOT, config), extra).get("train_dir")
        seq = seq_len_of(a.data_root, train_dir)
    else:
        seq = 0
    trials, best = [], None
    for bs in a.batch_sizes:
        name = f"cal-{stage}-torch-bs{bs}"
        r = run_trial(module, config, a.data_root, runs_root, name, a.steps, batch_args(bs, seq) + extra,
                      summary_file, key, a.timeout)
        r.update(engine="torch", per_device_batch_size=bs)
        trials.append(r)
        print(f"  {stage} torch batch {bs}: " + (f"{r['tokens_per_sec']:.0f} tok/s" if r["ok"] else f"failed ({r['error']})"))
        if not r["ok"]:
            break                       # larger batches will not fit either
        small_gain = best is not None and r["tokens_per_sec"] < best["tokens_per_sec"] * 1.03
        if best is None or r["tokens_per_sec"] > best["tokens_per_sec"]:
            best = r
        if small_gain:
            break                       # no longer getting meaningfully faster
    if best is None:
        return None, trials

    choice = {"engine": "torch", "per_device_batch_size": best["per_device_batch_size"],
              "tokens_per_sec": best["tokens_per_sec"]}
    if stage == "cpt" and "mlx" in a.engines and device.kind() == "mps":
        if not mlx_available():
            print("  mlx: not installed (pip install mlx mlx-lm); skipping")
        else:
            bs = best["per_device_batch_size"]
            r = run_trial("train.cpt_mlx", config, a.data_root, runs_root, f"cal-cpt-mlx-bs{bs}", a.steps,
                          batch_args(bs, seq) + extra, summary_file, key, a.timeout)
            r.update(engine="mlx", per_device_batch_size=bs)
            trials.append(r)
            if r["ok"]:
                ratio = r["tokens_per_sec"] / best["tokens_per_sec"]
                print(f"  cpt mlx batch {bs}: {r['tokens_per_sec']:.0f} tok/s ({ratio:.2f}x torch)")
                if ratio >= a.mlx_margin:
                    choice = {"engine": "mlx", "per_device_batch_size": bs, "tokens_per_sec": r["tokens_per_sec"],
                              "torch_fallback": {"per_device_batch_size": best["per_device_batch_size"]}}
            else:
                print(f"  cpt mlx: failed ({r['error']}); keeping PyTorch")
    return choice, trials


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True, help="profile JSON to write")
    p.add_argument("--stages", nargs="+", default=["cpt", "sft"], choices=list(STAGES))
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    p.add_argument("--steps", type=int, default=10, help="optimizer steps per trial")
    p.add_argument("--engines", nargs="+", default=["torch", "mlx"], choices=["torch", "mlx"])
    p.add_argument("--mlx-margin", type=float, default=1.5, help="MLX must be this much faster to be chosen")
    p.add_argument("--model", default=None, help="override model_name_or_path (tests use a tiny model)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="extra overrides for every trial")
    p.add_argument("--timeout", type=int, default=1800, help="seconds per trial")
    a = p.parse_args()

    info = device.describe()
    print(f"calibrating on {info['kind']}: {info['name']} ({info.get('memory_gb')} GB)")
    extra = list(a.set) + ([f"model_name_or_path={a.model}"] if a.model else [])
    runs_root = os.path.join(os.path.dirname(os.path.abspath(a.out)), "_calibration")
    profile = {"device": info, "created": time.strftime("%Y-%m-%d %H:%M"), "steps_per_trial": a.steps, "trials": {}}
    for stage in a.stages:
        resolved, _ = device.resolve({}, stage, profile={})
        choice, trials = calibrate_stage(stage, a, runs_root, extra)
        profile["trials"][stage] = trials
        if choice is None:
            print(f"  {stage}: every trial failed; training will use the per-device defaults")
            continue
        profile[stage] = {k: resolved[k] for k in ("precision", "optim", "dataloader_num_workers")}
        profile[stage].update(choice)
        print(f"  -> {stage}: {choice['engine']}, batch {choice['per_device_batch_size']}, "
              f"{choice['tokens_per_sec']:.0f} tok/s")
    shutil.rmtree(runs_root, ignore_errors=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    print("profile ->", a.out)


if __name__ == "__main__":
    main()
