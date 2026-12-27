#!/usr/bin/env bash
# End-to-end Stage 1 smoke test on a small fake A1 corpus (CPU, a few minutes).
# Usage: PY=python bash tests/smoke_stage1.sh <work_dir>
set -euo pipefail
PY="${PY:-python}"
T="${1:-.smoke}"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_SYMLINKS_WARNING=1

step() { echo; echo "=== $* ==="; }

step "fake A1 corpus"
"$PY" -m tests.make_fake_a1 --out "$T/a1"

step "eval prompts (OPUS fallback, no English XL-Sum, to keep downloads small)"
"$PY" -m data_prep.build_eval_prompts --skip-english-xlsum --translation-source opus \
      --output "$T/eval/prompts.jsonl"

step "fertility"
"$PY" -m data_prep.measure_fertility --input "$T/a1/test.txt" --train-file "$T/a1/train.txt" \
      --output "$T/data/reports/fertility.json"

step "prepare urdu (near-dedup, leak removal, decontamination)"
"$PY" -m data_prep.prepare_urdu --a1-dir "$T/a1" --out "$T/data/urdu" \
      --smoke --eval-prompts "$T/eval/prompts.jsonl" --workers 2

step "english replay (tiny)"
"$PY" -m data_prep.fetch_english --out "$T/data/english" --target-tokens 3e5 --heldout-docs 20 --a1-test "$T/a1/test.txt" \
      --smoke --eval-prompts "$T/eval/prompts.jsonl"

step "mixtures"
"$PY" -m data_prep.build_mixture --data-root "$T/data" --urdu-ratio 0.75 --total-tokens 1e6 --num-proc 1
"$PY" -m data_prep.build_mixture --data-root "$T/data" --urdu-ratio 0.5 --total-tokens 5e5 --num-proc 1
"$PY" -m data_prep.build_mixture --data-root "$T/data" --build-val --num-proc 1

step "sft (tiny caps)"
"$PY" -m data_prep.build_sft --config tests/sft_smoke.yaml --out "$T/data/sft" \
      --smoke --eval-prompts "$T/eval/prompts.jsonl" --a1-test "$T/a1/test.txt"

step "checks"
"$PY" -m pytest -q tests/test_stage1.py --work "$T"
