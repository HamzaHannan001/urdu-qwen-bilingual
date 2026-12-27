#!/usr/bin/env bash
# Stage 2 CPU smoke test: tiny random Qwen2 model on the Stage 1 smoke mixtures.
# Checks: full-FT training + dual eval, checkpoint resume, LoRA + merge, benchmark mode, calibration, plotting.
# Usage: PY=python bash tests/smoke_stage2.sh <stage1_smoke_dir>
set -euo pipefail
PY="${PY:-python}"
T="${1:-.smoke}"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_SYMLINKS_WARNING=1
TINY="$T/tiny-qwen"
COMMON=(--data-root "$T/data" --runs-root "$T/runs" --set "model_name_or_path=$TINY" train_dir=mixtures/u75_1M delete_checkpoints=false
        tokens_per_step=4096 per_device_batch_size=2 eval_max_blocks=4 eval_steps=3 save_steps=3
        logging_steps=1 report_to=none dataloader_num_workers=0 precision=fp32 learning_rate=1e-3)

step() { echo; echo "=== $* ==="; }

step "tiny model"
"$PY" -m tests.make_tiny_model --out "$TINY"

step "full fine-tuning, 6 steps"
"$PY" -m train.cpt --config configs/cpt_main.yaml "${COMMON[@]}" run_name=tiny-full max_steps=6

step "resume to 8 steps (must continue from checkpoint-6)"
"$PY" -m train.cpt --config configs/cpt_main.yaml "${COMMON[@]}" run_name=tiny-full max_steps=8

step "LoRA, 3 steps + merge"
"$PY" -m train.cpt --config configs/cpt_lora.yaml "${COMMON[@]}" run_name=tiny-lora max_steps=3 learning_rate=1e-3

step "benchmark mode"
"$PY" -m train.cpt --config configs/cpt_main.yaml "${COMMON[@]}" run_name=tiny-full --benchmark 2

step "calibration (tiny model, batch 1-2, writes hw_profile.json)"
"$PY" -m train.calibrate --data-root "$T/data" --out "$T/hw_profile.json" --stages cpt --batch-sizes 1 2 \
      --steps 3 --model "$TINY" --engines torch --set train_dir=mixtures/u75_1M eval_max_blocks=4 precision=fp32

step "plot + table"
"$PY" -m train.plot_curves "$T/runs/tiny-full" "$T/runs/tiny-lora" --out "$T/figs/curves.png" --rq1-table "$T/figs/table.md"

step "checks"
"$PY" -m pytest -q tests/test_stage2.py --work "$T"
