"""Plot CPT or SFT loss curves (train, Urdu val, English val) from Trainer logs.

    python -m train.plot_curves work/runs/cpt-u75-30M --out work/figures/cpt_main.png
    python -m train.plot_curves work/runs/abl-u50 work/runs/abl-u75 work/runs/abl-u90 work/runs/abl-u100 \
        --out work/figures/rq1_curves.png --rq1-table work/figures/rq1_table.md

    python -m train.plot_curves work/runs/sft-on-cpt work/runs/sft-on-base --out work/figures/sft_curves.png

The x-axis is tokens seen (millions) for CPT runs and conversations seen (thousands) for SFT
runs. A run's newest checkpoint trainer_state.json holds its log history; cpt_summary.json or
sft_summary.json supplies the step-0 ("before") losses.
"""
import argparse
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_run(run):
    states = sorted(glob.glob(os.path.join(run, "checkpoint-*", "trainer_state.json")),
                    key=lambda p: int(p.split("checkpoint-")[-1].split(os.sep)[0]))
    final_state = os.path.join(run, "trainer_state.json")   # written at the end of training
    src = final_state if os.path.exists(final_state) else (states[-1] if states else None)
    hist = json.load(open(src))["log_history"] if src else []
    summ = {}
    for name in ("cpt_summary.json", "sft_summary.json"):
        if os.path.exists(os.path.join(run, name)):
            summ = json.load(open(os.path.join(run, name), encoding="utf-8"))
    cfg_path = os.path.join(run, "resolved_config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    if "examples_per_step" in cfg:                # SFT: thousands of conversations
        tps = (cfg["examples_per_step"] * 1e3, "conversations seen (k)")
    else:                                          # CPT: millions of tokens
        tps = (cfg.get("tokens_per_step", 1), "tokens seen (M)")
    if summ.get("before"):
        hist = [{"step": 0, **summ["before"]}] + hist
    if summ.get("after"):
        last_step = max([h.get("step", 0) for h in hist] or [0])
        hist = hist + [{"step": last_step, **summ["after"]}]
    return hist, summ, tps


def series(hist, key, tps):
    pts = sorted({h["step"]: h[key] for h in hist if key in h}.items())
    return [s * tps[0] / 1e6 for s, _ in pts], [v for _, v in pts]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--rq1-table", help="write a markdown table of before/after PPL per run")
    a = p.parse_args()

    panels = [("loss", "train loss"), ("eval_ur_loss", "Urdu validation loss"),
              ("eval_en_loss", "English validation loss")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    rows, plotted = [], 0
    for run in a.runs:
        if not os.path.isdir(run):
            print(f"skip {run}: folder not found (has this run been trained yet?)")
            continue
        hist, summ, tps = load_run(run)
        if not any(k in h for h in hist for k, _ in panels):
            print(f"skip {run}: no training logs yet (no checkpoint-*/trainer_state.json or summary)")
            continue
        plotted += 1
        label = os.path.basename(os.path.normpath(run))
        for ax, (key, title) in zip(axes, panels):
            x, y = series(hist, key, tps)
            if x:
                ax.plot(x, y, label=label, marker="o" if key != "loss" else None, markersize=3)
            ax.set_title(title); ax.set_xlabel(tps[1]); ax.grid(alpha=0.3)
        b, f = summ.get("before", {}), summ.get("after", {})
        rows.append((label, b.get("eval_ur_loss"), f.get("eval_ur_loss"), b.get("eval_en_loss"), f.get("eval_en_loss")))
    if not plotted:
        raise SystemExit("nothing to plot: none of the runs has training logs. Train first, then re-run this.")
    axes[0].set_ylabel("cross-entropy (nats/token)")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=160)
    print("saved", a.out)

    if a.rq1_table:
        ppl = lambda v: f"{math.exp(v):.2f}" if v is not None else "-"  # noqa: E731
        lines = ["| run | Urdu PPL before | Urdu PPL after | English PPL before | English PPL after |",
                 "|---|---:|---:|---:|---:|"]
        lines += [f"| {r[0]} | {ppl(r[1])} | {ppl(r[2])} | {ppl(r[3])} | {ppl(r[4])} |" for r in rows]
        os.makedirs(os.path.dirname(a.rq1_table) or ".", exist_ok=True)
        open(a.rq1_table, "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
