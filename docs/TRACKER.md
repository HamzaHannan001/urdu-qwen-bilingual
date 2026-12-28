# Project tracker: Bilingual (Urdu–English) Qwen2.5-0.5B

CS 417, LLM Group 01 (Hamza, Junaid). Plan: [`PROJECT_PLAN.md`](PROJECT_PLAN.md).
Machine: Mac Studio, Apple M1 Max, 32 GB, about 150 GB free. Entry point: `python3.12 run.py <command>` (see the README).

Update this file whenever a task starts or finishes: tick it, move it, and add the date and your name.

## Current status

Stages 1–4 are complete on the balanced Mac run, including the [Independent Evaluation](RESULTS.md#independent-evaluation). See [results and limitations](RESULTS.md) for the matched comparisons and the separate Urdu pilot. Remaining work includes the manual worksheet, Hub release, demo, course report and final reproducibility check.

## Done

- [x] 2026-12-28 · Junaid (Codex) · Prepared the Stage 3 and results PR starting at 11:00 PKT. Corrected the Stage 4 demo and publication hints to preserve the selected root and budget. All 125 offline tests passed with an isolated copy of the Mac smoke fixtures. Rebuilt Stage 4 tables and the summary from a copy of the saved outputs. Both files matched byte for byte. Verified the seven main experiment exports against evaluation hashes.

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

### Stage 1: data (`python3.12 run.py stage1`)
Completed 2026-12-27, 21:16–21:34 PKT · Junaid (Codex) · Mac Studio, base revision `211bf80` with the SFT fixes below. Verified A1 splits and FLORES+ with prompt seed 2026.

- [x] 2026-12-27 · Junaid (Codex) · Froze 60 distinct prompts locally, 10 per task and answer language. SHA-256 `1ae4b4fb31468ffff68003abf3c20c219bcd8b637f0d5c8c87378a1e5263bc92`. Review redistribution before publishing.
- [x] 2026-12-27 · Junaid (Codex) · Qwen2.5-0.5B tokenizer `060db6499f32faf8b98477b0a26969ef7d8b9987` produced 2,552,961 tokens on 820,458 A1 test words (3.112 tokens/word).
- [x] 2026-12-27 · Junaid (Codex) · Retained 222,174 of 232,598 Urdu documents after dropping 671 near-duplicates, 51 held-out matches and 9,702 documents sharing 13-grams with protected text. Verified both held-out splits against all 2,373 originals each. No whole-document matches across splits after case and whitespace normalization.
- [x] 2026-12-27 · Junaid (Codex) · FineWeb-Edu `sample-10BT` yielded 12,000,169 training tokens in 14,625 documents, plus 2,000 validation and 2,000 held-out documents. No whole-document matches across splits after case and whitespace normalization.
- [x] 2026-12-27 · Junaid (Codex) · Built `u75_30M` (29,296 blocks), `u{50,75,90,100}_5M` (4,882 each), `val_ur` and `val_en` (500 each) with mixture seed 1234. Some raw documents exceeded the tokenizer context window. Verified all 49,824 packed blocks contain exactly 1,024 tokens. The cleaned Urdu pool contains 221,999,635 tokens including document separators.
- [x] 2026-12-27 · Junaid (Codex) · Two real-data checks failed on successive runs. No Robots reused one prompt ID for different conversations and 14 retained conversations had consecutive assistant replies. Added the original source row number to No Robots IDs and filtered malformed turns before deduplication. Rebuilt SFT offline from cached sources. One valid conversation previously excluded as a duplicate replaced a malformed conversation with the same opening prompt.
- [x] 2026-12-27 · Junaid (Codex) · SFT seed 417 yielded 62,636 conversations (58.35% Urdu), above the planned 40–60k pool. The split has 59,505 training and 3,131 validation examples with no repeated normalized first user messages. The original Stage 3 target was 15,000 examples per arm. See the recovery record below for actual counts.
- [x] 2026-12-27 · Junaid (Codex) · All 11 real Stage 1 tests and 116 separate offline tests passed. Verified input hashes, the frozen prompt snapshot and `stage1.ok`.

## Pending: needs the Mac

- [ ] **MLX engine (`train/cpt_mlx.py`)** still needs a matched real-model comparison. The first four steps reproduce the completed smoke checks.
  1. `python -m train.cpt_mlx --config configs/cpt_main.yaml --data-root .smoke/data --runs-root .smoke/runs --set model_name_or_path=.smoke/tiny-qwen train_dir=mixtures/u75_1M tokens_per_step=4096 per_device_batch_size=2 max_steps=6 eval_steps=3 save_steps=3 eval_max_blocks=4 delete_checkpoints=false run_name=tiny-mlx`
  2. Resume: the same command with `max_steps=8` must continue from `checkpoint-6`.
  3. `final/` loads with transformers: `python -m eval.perplexity --model mlx=.smoke/runs/tiny-mlx/final --dataset ur=.smoke/a1/test.txt --max-tokens 2000 --out .smoke/results/ppl-mlx`.
  4. `python -m train.plot_curves .smoke/runs/tiny-mlx --out .smoke/figs/mlx.png` draws all three curves.
  5. On the real model, a 50-step MLX run and a 50-step PyTorch run from the same start give similar loss curves.
  6. MLX API details that may need adjusting to the installed version: `mlx_lm.load`, `optim.join_schedules` / `cosine_decay`, `optim.clip_grad_norm`, `model.save_weights` / `load_weights`, restoring `opt.state` from a checkpoint.
  Until all of this passes, run stage 2 with `--engine torch`.

## Experiment log and remaining work

### Hugging Face access and publication
- [ ] Decide the Hub namespace: one member's username, or an organization both members join. Record it here: `<user>` = ______
- [ ] Create a **write** access token (Settings → Access Tokens)
- [x] 2026-12-27 · Junaid (Codex) · Verified project-local Hugging Face login and read 1,012 aligned English and Urdu FLORES+ devtest pairs. Publishing credentials are deferred.

### Stage 2: CPT (balanced Mac experiment)
- [x] 2026-12-27 · Junaid (Codex) · Ran `python3.12 run.py calibrate --engine torch` at 21:43–21:50 PKT on the M1 Max (24 GPU cores, 32 GiB). Base revision `211bf80`, Stage 1 outputs above, Qwen2.5-0.5B `060db6499f32faf8b98477b0a26969ef7d8b9987`, seed 42, PyTorch 2.16.0 MPS, full FP32 AdamW. Ten-step CPT trials measured 785.6, 864.4 and 850.3 tokens/s at batches 1, 2 and 4. Batch 4 increased swap. The local profile selected batch 2 for CPT and SFT (approximately 383 SFT tokens/s).
- [x] 2026-12-27 · Junaid (Codex) · Measured one 65,536-token benchmark update at 890 tokens/s and validation over 49,152 tokens at 5,152 tokens/s. A temporary checkpoint took 5.45 s and final export took 0.55 s. Estimated 9.45–9.73 h for the main run and 1.63–1.68 h per ablation, about 16–16.5 h overall including 31 validation passes, 13 checkpoint saves and five exports. These are short-run estimates. Long-run thermal effects, plotting and competing workloads may add time.
- [x] 2026-12-27 · Junaid (Codex) · Separately benchmarked disabling gradient checkpointing. Batch 2 reached 949.6 tokens/s but increased swap by about 1 GiB. Batch 1 measured 894.1 tokens/s over ten short updates and 944.5 tokens/s for one 65,536-token update with normal memory pressure and no additional swap. That suggests roughly 15–16 h if validation and save rates hold. The project defaults and saved profile still use the standard recipe.
- [x] 2026-12-27 · Junaid (Codex) · Verified batch 1 with gradient checkpointing off at 22:00–22:09 PKT on `u75_30M`. Four separate benchmark updates of 131,072 tokens each took 555.3 s (944.1 tokens/s). Median GPU use was 99%. All 111 samples showed normal memory pressure, with no additional swap or thermal warnings. Loss moved from 2.608 to 2.598, 3.606 and 3.362 during the abbreviated learning rate schedule. These timings establish throughput only.
- [x] 2026-12-27 · Junaid (Codex) · Stopped the standard `cpt-u75-30M` run intentionally at 22:38 PKT after 12 of 229 steps (started 22:09). Preserved the original inputs and logs. No partial weights were reused. All five runs must fit in the original nine-hour window.
- [x] 2026-12-27 · Junaid (Codex) · Before the main CPT run, Qwen2.5-0.5B measured validation loss 2.6462 (PPL 14.10) on Urdu and 2.7324 (PPL 15.37) on English, 100 × 1,024 tokens per language. These are validation baselines only.
- [x] 2026-12-27 · Junaid (Codex) · The original first step took 138.10 s (949 tokens/s) while the callback reported 1,370. Reset the evaluation timer at train start so baseline validation no longer inflates throughput. The first balanced step took 138.34 s and logged 946.6 tokens/s. The offline suite passed 122 tests, covering both budgets for RQ1 and RQ2 and blocking Hub publication with a mismatched budget.
- [x] 2026-12-27 · Junaid (Codex) · Prepared `work/balanced` with the same frozen prompts, source splits, validation sets and seed 1234. All 11 Stage 1 checks passed. The main mixture contains 14,648 blocks (14,999,552 tokens). Each RQ1 mixture contains 2,441 blocks (2,499,584 tokens). Stage 2 used `--root work/balanced --budget balanced`. The Stage 3 recovery root below links to those data and CPT exports.
- [x] 2026-12-27 · Junaid (Codex) · Started `cpt-u75-15M` at 22:39:58 PKT. Queued `abl-u50`, `abl-u75`, `abl-u90` and `abl-u100` sequentially with a common cutoff of 07:09 PKT on 2026-12-28. Each starts from the same base Qwen revision as calibration. PyTorch MPS, full FP32 AdamW, seed 42, 128 main or 64 comparison accumulation steps. Local launcher `work/stage2_balanced.py` overrides `per_device_batch_size=1 gradient_checkpointing=false logging_steps=1` and `save_steps=25` (main) or `save_steps=20` (comparisons). Preserve these overrides on resume. Verified all five exports by 06:17 PKT on 2026-12-28. Main validation perplexity changed from 14.10 to 7.27 on Urdu and from 15.37 to 15.43 on English.
- [x] 2026-12-28 · Junaid (Codex) · Generated `work/balanced/figures/rq1_curves.png` and `rq1_table.md`. Final Urdu / English validation perplexities at 2.5M tokens were 10.61 / 15.38 (50% Urdu), 10.19 / 15.44 (75%), 10.12 / 15.57 (90%) and 10.09 / 15.79 (100%).

### Stage 3: SFT (matched Mac runs)
- [x] 2026-12-27 · Junaid (Codex) · Tested optional assistant-only logits on top of `7b5db04`. Tiny Qwen loss and gradient comparisons passed at batch sizes 1 and 2. After resolving a CPU/MPS mismatch in the test harness with the trainer's CPU setting, training and both validation losses agreed within 0.00001 on the tiny fixture. All 124 offline tests passed.
- [x] 2026-12-28 · Junaid (Codex) · The 192-conversation benchmark measured 1,116 tokens/s over three updates. The initial estimate in `work/balanced/stage3_estimate.json` selected 10,517 examples for a 165-step schedule. The CPT arm exhausted MPS memory during update 83 at 06:54 PKT. The base arm had not started.
- [x] 2026-12-28 · Junaid (Codex) · Started recovery at 08:13 PKT under `work/sft6400` with a 10:00 PKT deadline. Copied checkpoint 75 and kept its optimizer and schedule. Both arms use the first 100 updates of the same seed-42 length-grouped order (6,400 conversations), batch 1, accumulation 64, assistant-only logits, logging every step and saving every 25. Enabled non-reentrant activation checkpointing for updates 76–100 and cleared the MPS cache at update boundaries during recovery and the base run. The config's 10,517 is the original pool size. Both trainer states confirm step 100 of 165. Each local `training_window.json` records the actual budget.
- [x] 2026-12-28 · Junaid (Codex) · `sft-on-cpt` verified at 08:30 PKT. Steps 76–82 reproduced the interrupted run’s logged loss, gradient norm and learning rate. Reached 100 updates and exported the model. On 200 validation examples per language, assistant-token perplexity improved from 11.17 to 5.23 (Urdu) and 16.74 to 8.20 (English).
- [x] 2026-12-28 · Junaid (Codex) · `sft-on-base` trained from Qwen2.5-0.5B from 08:30 to 09:19 PKT. Validation perplexity improved from 17.08 to 6.50 (Urdu) and 16.48 to 8.19 (English). Compared with this control, the CPT arm had 19.6% lower Urdu perplexity and 0.09% higher English perplexity. These are validation results only.
- [x] 2026-12-28 · Junaid (Codex) · Replayed the sampler and matched the original checkpoint’s padded token count, the 25 resumed batch hashes and all 100 control batch hashes. Both runs used 3,839 Urdu and 2,561 English conversations (2,895,240 tokens before padding). All 100 learning rates matched and all logged losses and gradient norms were finite. Both comparisons passed input checks. Reloaded both exports offline and checked for finite logits on Urdu and English prompts. All 383 memory samples showed normal pressure.
- [x] 2026-12-28 · Junaid (Codex) · Generated and checked `work/sft6400/figures/sft_curves.png`. Use the recovery root for the evaluation and deliverables below. It depends on the original balanced data and CPT exports.

### Stage 4: evaluation (`python3.12 run.py stage4 --root work/sft6400 --budget balanced`)
- [x] 2026-12-28 · Junaid (Codex) · Ran the automated Stage 4 checks from 09:22 to 09:55 PKT on the M1 Max with the matched exports, balanced CPT checkpoints and 60 frozen prompts. Ran generation first to overlap local perplexity with judge processing. The shared ledger showed USD 0.028807 spent and no pending reservations at launch.
- [x] 2026-12-28 · Junaid (Codex) · Verified all 27 perplexity and bits-per-byte measurements. Each of nine models scored the same 191,507 Urdu test tokens (37 documents), 199,368 FineWeb held-out tokens (246 documents) and 184,924 WikiText-103 test tokens (37 articles), using 1,024-token windows and stride 512. The 200k cap selects a prefix of complete documents. No normalized whole-document overlap between FineWeb held-out and train or validation.
- [x] 2026-12-28 · Junaid (Codex) · RQ1 at 2.5M tokens per ratio. Urdu test perplexity fell from 9.14 at 50% Urdu to 8.70 at 75%. Going to 100% improved it only to 8.61 while FineWeb rose from 13.55 to 13.81 and WikiText from 12.22 to 12.43. Retain 75% Urdu as the compromise. The separate 15M main run reached 6.29 Urdu, 13.58 FineWeb and 12.24 WikiText.
- [x] 2026-12-28 · Junaid (Codex) · All 300 answers matched their frozen prompts and references. Generated 60 answers per model with greedy decoding, batch 8, repetition penalty 1.1 and a 512-token limit. Both SFT models reached that limit on 26 answers. For CPT → SFT, all 26 were Urdu, including 18 detected loops. Language matching alone overstates answer quality.
- [x] 2026-12-28 · Junaid (Codex) · GPT-6.2 Sol via Batch, medium effort, 2,048-token cap. All 300 ratings and 240 comparisons finished normally. Pointwise used 198,979 input and 29,415 output tokens (0 reported reasoning). Pairwise used 162,156 input and 16,458 output (781 reasoning). Peak completion was 150 tokens. The full batches cost USD 0.590500 at the recorded rates. Ledger total USD 0.619307 including prior checks, no pending holds.
- [x] 2026-12-28 · Junaid (Codex) · Both orders were valid for each of 60 prompts per comparison. CPT → SFT scored 44.2% against direct SFT (18 consistent wins, 26 losses, 9 ties, 7 order changes) and 41.3% against Instruct (21 wins, 31 losses, 4 ties, 4 order changes). A tie counts as half a win. Both intervals include 50%.
- [x] 2026-12-28 · Junaid (Codex) · [Independent Evaluation](RESULTS.md#independent-evaluation) from 10:57 to 10:59 PKT. GPT-6.3 Astra (High) independently scored the same 15 responses, then compared its ratings with GPT-6.2 Sol. It agreed with 14 decisions (93.3%), partly agreed on `sum-ur-09` and disagreed with none. Of 60 criterion scores, 46 matched exactly and 55 were within one point. Saved the comparison in `work/sft6400/review-astra/summary.md`. This measures agreement between two AI reviewers. The original scores and blank human worksheet are unchanged.
- [ ] Human review and agreement rate on the 15-item worksheet in `work/sft6400/results/judge/spot_check.md`. Keep the reviewer’s decisions independent of the Independent Evaluation.
- [x] 2026-12-28 · Junaid (Codex) · Generated `work/sft6400/results/report_tables.md` and `summary.json`, inspected both charts and annotated ten cases in `failure_analysis.md`. Recorded Hub revisions, prompt digest and scoring counts in `evaluation_inputs.json`. The experiment ran on `7b5db04` with the local Stage 3 changes described above. Local artifacts include restricted evaluation material and stay outside Git.
- [x] 2026-12-28 · Junaid (Codex) · RQ2 over 60 matched prompts. CPT → SFT scored 5.20/10 vs 4.96 for direct SFT. The unrounded paired difference was +0.233 (95% bootstrap CI −0.033 to +0.521, bootstrap p = 0.094, Wilcoxon p = 0.155). No clear difference in answer quality. Urdu test perplexity improved by 25.2% (8.95 to 6.70), with increases of 0.32% on FineWeb and 1.95% on WikiText. These results use a single seed and 6,400 conversations per arm.

### Separate Urdu pilot after Stage 4
- [x] 2026-12-28 · Junaid (Codex) · Started at 10:38 PKT in `work/urdu-pilot` on the same local revision. Copied and verified CPT → SFT checkpoint 75, reset the optimizer and shuffled examples without grouping by length. One PyTorch pass over 1,347 Urdu and 429 English conversations, including synthetic and original training examples. Data seed 41728, trainer seed 42, batch 1, accumulation 16, learning rate 0.000015 and a 768-token limit. Kept this additional training separate from the matched RQ2 runs.
- [x] 2026-12-28 · Junaid (Codex) · Exported at 10:47 PKT after 111 updates over 391,252 tokens. All logged losses and gradient norms were finite. On 96 validation examples per language, assistant perplexity worsened from 6.18 to 7.29 in Urdu and 7.21 to 7.45 in English.
- [x] 2026-12-28 · Junaid (Codex) · Completed local checks at 10:49 PKT. On 40 new Urdu questions with a 160-token cap, blinded AI scoring with a second review gave the pilot 5 passes, checkpoint 75 and the original final model 0 each. English passes were 5, 3 and 4 out of 8 respectively. No human scores or paid judging. The pilot missed all eight factual questions. On the original 60 prompts at 512 tokens, Urdu cutoffs were 2/30, 1/30 and 26/30 respectively. Translation into English fell from 21.76 chrF++ at step 75 to 17.67. Kept the pilot experimental and the Stage 4 results unchanged.

### Deliverables
- [ ] Upload the CPT model after Stage 2: `python3.12 run.py publish --root work/sft6400 --budget balanced --hf-user <user>` (private)
- [ ] Upload both SFT models after Stage 3 (same command; already-uploaded models are updated)
- [ ] Re-run `publish` after Stage 4 so the model cards include the evaluation results
- [ ] Review the three model cards; at submission make the repos public (`publish --public`) and put the links in the README and report
- [ ] Gradio demo (`python3.12 run.py demo --root work/sft6400`); optional HF Space
- [x] 2026-12-28 · Junaid (Codex) · Recorded [ten failure cases](RESULTS.md#failure-analysis) and the limits of the script check.
- [ ] Report, 4–6 pages (data, method, results, RQ1, RQ2, failures, limitations; state the budgets and the training engine used)
- [x] 2026-12-28 · Junaid (Codex) · Added README results, charts, checksums and publication instructions.
- [ ] Add verified Hugging Face links after release.
- [ ] Final reproducibility check and submission

## Notes

- FLORES+ is gated: accept its terms with the HF account you log in with, or explicitly choose `--translation-source opus` before freezing the benchmark.
- The earlier Colab attempt did not finish. The completed Mac run used fresh Stage 1 outputs.
- If calibration shows full fine-tuning is too slow, use `--lora` for every stage (RQ2 needs both SFT runs identical).
