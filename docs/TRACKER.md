# Project tracker: Bilingual (Urdu–English) Qwen2.5-0.5B

CS 417, LLM Group 01 (Hamza, Junaid). Plan: [`PROJECT_PLAN.md`](PROJECT_PLAN.md).
Machine: Mac Studio, Apple M1 Max, 32 GB, about 150 GB free. Entry point: `python3.12 run.py <command>` (see the README).

Update this file whenever a task starts or finishes: tick it, move it, and add the date and your name.

## Done

- [x] 2026-12-27 · Junaid (Codex) · Reviewed the local pipeline before the first experiment. Fixed unequal packing across chunks, checked RQ2 starting weights, blocked incomplete Hub exports and released holds on interrupted pre-submission uploads. All 114 offline tests passed. Repacked and reloaded 976 blocks from cached smoke inputs. Real training and full scoring remain pending.
- [x] 2026-12-27 · Junaid (Codex) · Set GPT-6.2 Sol to medium and verified both uploaded Batch request files. Six synthetic Urdu/English prompts (QA, translation and summarization) with two candidate answers each produced 12 valid pointwise and 12 valid pairwise judgments. Pointwise used 6,533 input and 1,186 completion tokens. Pairwise used 5,532 and 822. At Batch rates this totals USD 0.022105. The API reported zero reasoning tokens. Peak completion was 134, no truncations or order flips. Retain the 2,048 cap. These are pilot measurements only. All 112 offline tests passed.
- [x] 2026-12-27 · Junaid (Codex) · Set Stage 4 to GPT-6.2 Sol via Batch by default. Added a shared USD 15 local limit for OpenAI scoring. All 112 offline tests passed with the existing Mac fixtures. Simulated 300 pointwise and 240 pairwise results in reverse order, verified cache reuse and checked the installed SDK with mocked HTTP. No live submissions or model performance measurements.
- [x] 2026-12-27 · Junaid (Codex) · Added optional checkout-local `.env` credentials and a blank `.env.example` for Stage 4 and direct judge commands. All 102 offline tests passed with the existing Mac smoke artifacts. Verified OpenAI selection with a dummy key. No external scoring or API authentication test was run.
- [x] 2026-12-27 · Junaid (Codex) · Ran `python3.12 run.py download-a1-corpus` on the Mac. All 658,889,875 bytes matched the Drive sizes and SHA-256 digests. The Stage 1 reader counted 232,598 train, 2,373 validation and 2,373 test documents. A second run reused all three files. The offline suite passed 93 checks including eight downloader tests.
- [x] 2026-12-27 · Junaid (Codex) · Measured Qwen fertility on all 2,373 A1 test documents. The tokenizer produced 2,552,961 tokens from 820,458 words (3.112 tokens per word). The standalone check wrote `work/a1-check/fertility.json`. Stage 1 will generate its own report.
- [x] 2026-12-27 · Junaid (Codex) · Ran all Mac smoke scripts on M1 Max MPS with Python 3.12.11. Stage 1 passed 10 checks in 142 s, Stage 2 passed 10 in 44 s and Stages 3–4 passed 15 in 90 s. The combined suite passed 85 tests with no skips using those artifacts. Mock judging produced 150 pointwise and 200 pairwise ratings.
- [x] 2026-12-27 · Junaid (Codex) · Fixed a Mac shutdown hang after stopping a FineWeb stream mid-shard. Bounded synchronous reads reproduced every English split. The optimized synthetic A1 builder took 3.12 s versus 27.36 s with identical files on cached input. Streaming the OPUS and WikiText test splits avoids preparing their training sets.
- [x] 2026-12-27 · Junaid (Codex) · On the same tiny Qwen and 5,729 scored Urdu tokens, skipping context-only projection reduced median MPS perplexity time from 213 to 139 ms at batch 1 and 190 to 130 ms at batch 4. Three timed samples per setting after warmup, synchronized MPS. Relative loss difference below 0.00001. These are smoke measurements only.
- [x] 2026-12-27 · Junaid (Codex) · Tiny CPT calibration measured 9,076 tokens/s at batch 1 and 11,444 at batch 2. Current MPS driver memory rose from 2.40 to 4.99 GB across those trials. These readings are point samples. Calibrate the real model separately.
- [x] 2026-12-27 · Junaid (Codex) · MLX passed the 1M-token smoke mixture checks below through step 4, including resume from checkpoint 6 to step 8, Transformers reload, perplexity and plotting.
- [x] 2026-12-27 · Junaid (Codex) · Froze 102 packages with `.venv/bin/python -m pip freeze --exclude-editable` into `requirements-lock.txt`. A fresh setup reproduced the file byte for byte and passed the same 85 tests. Keep the Mac environment fixed during experiments. Refresh only after deliberate dependency updates and a complete smoke run.
- [x] 2026-12-27 · Junaid (Codex) · Ran `python3.12 run.py setup` and `check` on the Mac. Dependency checks passed. M1 Max MPS, PyTorch 2.16.0, MLX 0.33.0, mlx-lm 0.32.2. Initial CPT and SFT batch 4, fp32, AdamW. Calibration remains pending.
- [x] 2026-12-27 · Junaid (Codex) · Fixed split isolation and filtering, validation gates, checkpoint resume, input checks, judge attribution and RQ2 reporting. Offline suite passed 62 tests with 18 fixture-dependent skips. The strided evaluation test also passed separately on MPS.
- [x] 2026-12-27 · Junaid (Codex) · On tiny synthetic inputs, PyTorch and MLX resumed CPT from step 6 to 8. Reloaded the MLX export with Transformers and plotted curves. Exercised both SFT paths through generation, mock scoring and aggregation. These checks establish pipeline behavior only.
- [x] Assignment 1 Urdu corpus: 658.89 MB including separators, 237,344 docs, train/val/test on [Drive](https://drive.google.com/drive/folders/1t7yA6X2kbKrWQQKJ1jt-8OS-pPrxtR2T)
- [x] Project plan (`docs/PROJECT_PLAN.md`)
- [x] Stage 1 code: fertility, near-dedup and decontamination, English replay, mixture builder, SFT builder, frozen eval prompts (FLORES+, explicit OPUS-100 alternative), tests
- [x] Stage 2 code: CPT on PyTorch (full or LoRA), dual Urdu/English eval, resume, benchmark mode, loss curves, RQ1 table
- [x] Stage 3 code: SFT in ChatML with assistant-only loss (SFT on CPT and SFT on base)
- [x] Stage 4 code: perplexity, generation, automatic metrics, LLM judge (Gemini, Groq, OpenAI, Anthropic), aggregation, Hub upload with model cards, Gradio demo
- [x] Repo on GitHub: HamzaHannan001/urdu-qwen-bilingual
- [x] Decision: all runs on the Mac Studio, at the budgets in plan §0.2 (2026-12-27)
- [x] Hardware-agnostic pipeline (2026-12-27):
  - `train/device.py`: detects CUDA / MPS / CPU and fills `auto` config keys (precision, optimizer, batch size, workers); used by training, evaluation and the demo
  - `train/calibrate.py`: benchmarks batch sizes (and MLX on Apple silicon), writes `work/hw_profile.json`
  - `run.py`: one cross-platform entry point (setup, stages 1–4, calibration, demo); replaces the Colab notebooks and `run_local.ps1`, which were removed
  - Configs carry the adopted budgets (30M main CPT, 4 × 5M ablations, 15k-conversation 1-epoch SFT)
  - Verified on CPU (Windows): unit tests (17 passed), Stage 2 smoke incl. calibration (10 passed), Stage 3–4 smoke (15 passed), `run.py --dry-run`

## Pending: needs the Mac

- [ ] **MLX engine (`train/cpt_mlx.py`)** still needs a matched real-model comparison. The first four steps reproduce the completed smoke checks.
  1. `python -m train.cpt_mlx --config configs/cpt_main.yaml --data-root .smoke/data --runs-root .smoke/runs --set model_name_or_path=.smoke/tiny-qwen train_dir=mixtures/u75_1M tokens_per_step=4096 per_device_batch_size=2 max_steps=6 eval_steps=3 save_steps=3 eval_max_blocks=4 delete_checkpoints=false run_name=tiny-mlx`
  2. Resume: the same command with `max_steps=8` must continue from `checkpoint-6`.
  3. `final/` loads with transformers: `python -m eval.perplexity --model mlx=.smoke/runs/tiny-mlx/final --dataset ur=.smoke/a1/test.txt --max-tokens 2000 --out .smoke/results/ppl-mlx`.
  4. `python -m train.plot_curves .smoke/runs/tiny-mlx --out .smoke/figs/mlx.png` draws all three curves.
  5. On the real model, a 50-step MLX run and a 50-step PyTorch run from the same start give similar loss curves.
  6. MLX API details that may need adjusting to the installed version: `mlx_lm.load`, `optim.join_schedules` / `cosine_decay`, `optim.clip_grad_norm`, `model.save_weights` / `load_weights`, restoring `opt.state` from a checkpoint.
  Until all of this passes, run stage 2 with `--engine torch`.
- [ ] **Calibration on the Mac**: `python3.12 run.py calibrate` (after stage 1). Record the chosen engine, batch size and tokens/s here, and the projected hours for the 30M-token run.

## To do

### Hugging Face setup (can be done now, before training; README "Hugging Face Hub")
- [ ] Decide the Hub namespace: one member's username, or an organization both members join. Record it here: `<user>` = ______
- [ ] Create a **write** access token (Settings → Access Tokens)
- [ ] Accept the FLORES+ dataset terms with the same account (needed for Stage 1)
- [ ] Run `python3.12 run.py hf-login` with that token and verify the reported account

### Stage 1: data (`python3.12 run.py stage1`)
- [ ] Frozen eval prompts (`eval/prompts.jsonl`); commit the file once built
- [ ] Urdu corpus (near-dedup, decontamination)
- [ ] English replay (12M tokens)
- [ ] Mixtures: `u75_30M`, `u{50,75,90,100}_5M`, `val_ur`, `val_en`
- [ ] SFT dataset
- [ ] `tests/test_stage1.py` passes

### Stage 2: CPT (`python3.12 run.py stage2`)
- [ ] Calibration (see "Pending" above)
- [ ] Main CPT run `cpt-u75-30M`, with loss curves
- [ ] RQ1 ablations `abl-u50`, `abl-u75`, `abl-u90`, `abl-u100`
- [ ] RQ1 plot and table

### Stage 3: SFT (`python3.12 run.py stage3`)
- [ ] `sft-on-cpt`
- [ ] `sft-on-base` (RQ2 control, identical settings)
- [ ] SFT loss curves

### Stage 4: evaluation (`python3.12 run.py stage4`)
- [ ] Perplexity: Base, Instruct, CPT, both SFT models, ablations
- [ ] Generations (chat and few-shot) and automatic metrics
- [ ] Record the served model, token usage, truncations and cumulative spending for the full evaluation. Include the pilot in the USD 15 budget.
- [ ] LLM judge: pointwise and pairwise
- [ ] Judge spot check (15 items) and agreement rate
- [ ] Aggregate tables and figures (`work/results/report_tables.md`)
- [ ] RQ2 significance test

### Deliverables
- [ ] Upload the CPT model after Stage 2: `python3.12 run.py publish --hf-user <user>` (private)
- [ ] Upload both SFT models after Stage 3 (same command; already-uploaded models are updated)
- [ ] Re-run `publish` after Stage 4 so the model cards include the evaluation results
- [ ] Review the three model cards; at submission make the repos public (`publish --public`) and put the links in the README and report
- [ ] Gradio demo (`python3.12 run.py demo`); optional HF Space
- [ ] Failure-case analysis (forgetting, repetition, omissions, script errors)
- [ ] Report, 4–6 pages (data, method, results, RQ1, RQ2, failures, limitations; state the budgets and the training engine used)
- [ ] README results table and HF links
- [ ] Final reproducibility check and submission

## Notes

- FLORES+ is gated: accept its terms with the HF account you log in with, or explicitly choose `--translation-source opus` before freezing the benchmark.
- An earlier Stage 1 attempt on Colab didn't finish; Stage 1 starts fresh on the Mac.
- If calibration shows full fine-tuning is too slow, use `--lora` for every stage (RQ2 needs both SFT runs identical).
