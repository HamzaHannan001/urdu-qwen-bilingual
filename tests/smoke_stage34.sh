#!/usr/bin/env bash
# Stage 3+4 CPU smoke test on the tiny random Qwen2 from smoke_stage2.sh (run that first).
# Checks the plumbing only (a random 10M-param model writes gibberish): SFT full/resume/LoRA/benchmark,
# perplexity, generation (chat + few-shot), auto metrics, mock judge, aggregation, model card, demo.
# Usage: PY=python bash tests/smoke_stage34.sh <stage1_smoke_dir>
set -euo pipefail
PY="${PY:-python}"
T="${1:-.smoke}"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_SYMLINKS_WARNING=1
CPT="$T/runs/tiny-full/final"
R="$T/results"
COMMON=(--data-root "$T/data" --runs-root "$T/runs" --set max_length=512 examples_per_step=4 delete_checkpoints=false
        per_device_batch_size=2 eval_max_examples=6 eval_steps=3 save_steps=3 logging_steps=1 report_to=none
        dataloader_num_workers=0 precision=fp32 learning_rate=1e-3 num_proc=1 sample_max_new_tokens=8)
step() { echo; echo "=== $* ==="; }
rm -rf "$R" "$T/runs/tiny-sft-cpt" "$T/runs/tiny-sft-base" "$T/runs/tiny-sft-lora" "$T/runs/tiny-sft-cpt-benchmark"

step "SFT on the tiny CPT model, 6 steps"
"$PY" -m train.sft --config configs/sft_on_cpt.yaml "${COMMON[@]}" "model_name_or_path=$CPT" run_name=tiny-sft-cpt max_steps=6
step "resume to 8 steps"
"$PY" -m train.sft --config configs/sft_on_cpt.yaml "${COMMON[@]}" "model_name_or_path=$CPT" run_name=tiny-sft-cpt max_steps=8
step "SFT on the tiny base model (RQ2 control), 4 steps"
"$PY" -m train.sft --config configs/sft_on_base.yaml "${COMMON[@]}" "model_name_or_path=$T/tiny-qwen" run_name=tiny-sft-base max_steps=4
step "SFT LoRA + merge, 3 steps"
"$PY" -m train.sft --config configs/sft_lora.yaml "${COMMON[@]}" "model_name_or_path=$CPT" run_name=tiny-sft-lora max_steps=3 learning_rate=1e-3
step "SFT benchmark"
"$PY" -m train.sft --config configs/sft_on_cpt.yaml "${COMMON[@]}" "model_name_or_path=$CPT" run_name=tiny-sft-cpt --benchmark 2

step "perplexity"
"$PY" -m eval.perplexity --model "base=$T/tiny-qwen" --model "abl-u75=$CPT" --model "abl-u100=$T/runs/tiny-lora/final" \
     --model "sft-on-cpt=$T/runs/tiny-sft-cpt/final" --model "sft-on-base=$T/runs/tiny-sft-base/final" \
     --dataset "ur=$T/a1/test.txt" --dataset "en_fineweb=$T/data/english/heldout.jsonl.gz" --dataset en_wikitext=hf:wikitext \
     --max-tokens 6000 --batch-size 1 --out "$R/ppl"   # batch 1: CPU RAM
"$PY" -m eval.perplexity --model "base=$T/tiny-qwen" --dataset "ur=$T/a1/test.txt" --max-tokens 6000 --out "$R/ppl"   # resumable: skips

step "generation (chat + few-shot)"
GEN=(--prompts "$T/eval/prompts.jsonl" --out "$R/generations" --max-new-tokens 12 --batch-size 8)
"$PY" -m eval.generate "${GEN[@]}" --model "sft-on-cpt=$T/runs/tiny-sft-cpt/final" --model "sft-on-base=$T/runs/tiny-sft-base/final"
"$PY" -m eval.generate "${GEN[@]}" --model "base=$T/tiny-qwen" --mode fewshot

step "automatic metrics"
"$PY" -m eval.auto_metrics --gens "$R/generations" --out "$R/auto_metrics.json"

step "mock judge"
"$PY" -m eval.judge pointwise --backend mock --models sft-on-cpt sft-on-base base --gens "$R/generations" --out "$R/judge"
"$PY" -m eval.judge pointwise --backend mock --models sft-on-cpt --gens "$R/generations" --out "$R/judge"  # all cached
"$PY" -m eval.judge pairwise --backend mock --pair sft-on-cpt:sft-on-base --pair sft-on-cpt:base --gens "$R/generations" --out "$R/judge"
"$PY" -m eval.judge spotcheck --n 5 --gens "$R/generations" --out "$R/judge"

step "aggregate"
"$PY" -m eval.aggregate --results "$R" --models sft-on-cpt sft-on-base base --rq2 sft-on-cpt sft-on-base \
     --rq1-models abl-u75 abl-u100 --rq1-base base

step "SFT curves"
"$PY" -m train.plot_curves "$T/runs/tiny-sft-cpt" "$T/runs/tiny-sft-base" --out "$R/figs/sft_curves.png"

step "model card (no upload)"
"$PY" -m train.push_model --run "$T/runs/tiny-sft-cpt" --repo someone/tiny-test --kind sft --results "$R" --card-only

step "checks"
"$PY" -m pytest -q tests/test_stage34.py --work "$T"
