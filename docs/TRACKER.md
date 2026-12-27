# Project tracker: Bilingual (Urdu–English) Qwen2.5-0.5B

CS 417, LLM Group 01 (Hamza, Junaid). Plan: [`PROJECT_PLAN.md`](PROJECT_PLAN.md).
Machine: Mac Studio, Apple M1 Max, 32 GB, about 150 GB free. Entry point: `python3 run.py <command>` (see the README).

Update this file whenever a task starts or finishes: tick it, move it, and add the date and your name.

## Done

- [x] Assignment 1 Urdu corpus: 655 MB, 237k docs, train/val/test on [Drive](https://drive.google.com/drive/folders/1t7yA6X2kbKrWQQKJ1jt-8OS-pPrxtR2T)
- [x] Project plan (`docs/PROJECT_PLAN.md`)
- [x] Stage 1 code: fertility, near-dedup and decontamination, English replay, mixture builder, SFT builder, frozen eval prompts (FLORES+, OPUS-100 fallback), tests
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

## Pending: needs the Mac (could not be tested on the development machine)

Whoever is on the Mac picks these up first, in this order.

- [ ] **`python3 run.py setup`** on macOS: venv, PyTorch with MPS, packages, `mlx` + `mlx-lm`. `python3 run.py check` should report `"kind": "mps"` and batch 4 for CPT.
- [ ] **Pin library versions**: once setup and the smoke tests pass, freeze the exact versions and commit them, so all runs use the same libraries:
  `.venv/bin/pip freeze --exclude-editable > requirements-lock.txt && git add requirements-lock.txt && git commit -m "Pin package versions from the Mac" && git push`
  From then on `python3 run.py setup` on macOS installs from the lock file. Update the lock only on purpose (and note why here); don't upgrade packages mid-project.
- [ ] **Smoke tests on MPS**: `PY=.venv/bin/python bash tests/smoke_stage1.sh .smoke`, then `smoke_stage2.sh` and `smoke_stage34.sh`. They only ran on CPU so far. Watch for ops falling back to the CPU and for fp16 inference problems (if generation produces NaN or garbage, change `inference_dtype` for MPS in `train/device.py` to float32).
- [ ] **MPS peak memory**: `device.peak_memory_gb()` reports MPS *current* driver memory (PyTorch has no MPS peak API). Check that the numbers in benchmark summaries look plausible.
- [ ] **MLX engine (`train/cpt_mlx.py`): written but never run.** Verify on the Mac:
  1. `python -m train.cpt_mlx --config configs/cpt_main.yaml --data-root .smoke/data --runs-root .smoke/runs --set model_name_or_path=.smoke/tiny-qwen train_dir=mixtures/u75_1M tokens_per_step=4096 per_device_batch_size=2 max_steps=6 eval_steps=3 save_steps=3 eval_max_blocks=4 delete_checkpoints=false run_name=tiny-mlx`
  2. Resume: the same command with `max_steps=8` must continue from `checkpoint-6`.
  3. `final/` loads with transformers: `python -m eval.perplexity --model mlx=.smoke/runs/tiny-mlx/final --dataset ur=.smoke/a1/test.txt --max-tokens 2000 --out .smoke/results/ppl-mlx`.
  4. `python -m train.plot_curves .smoke/runs/tiny-mlx --out .smoke/figs/mlx.png` draws all three curves.
  5. On the real model, a 50-step MLX run and a 50-step PyTorch run from the same start give similar loss curves.
  6. MLX API details that may need adjusting to the installed version: `mlx_lm.load`, `optim.join_schedules` / `cosine_decay`, `optim.clip_grad_norm`, `model.save_weights` / `load_weights`, restoring `opt.state` from a checkpoint.
  Until all of this passes, run stage 2 with `--engine torch`.
- [ ] **Calibration on the Mac**: `python3 run.py calibrate` (after stage 1). Record the chosen engine, batch size and tokens/s here, and the projected hours for the 30M-token run.

## To do

### Setup (Mac)
- [ ] Download the A1 `train_data/` from Drive to the Mac
- [ ] Set `GEMINI_API_KEY` (free, aistudio.google.com)

### Hugging Face setup (can be done now, before training; README "Hugging Face Hub")
- [ ] Decide the Hub namespace: one member's username, or an organization both members join. Record it here: `<user>` = ______
- [ ] Create a **write** access token (Settings → Access Tokens)
- [ ] Accept the FLORES+ dataset terms with the same account (needed for Stage 1)
- [ ] `.venv/bin/hf auth login` on the Mac with that token; `.venv/bin/hf auth whoami` shows the account

### Stage 1: data (`python3 run.py stage1 --a1 <dir>`)
- [ ] Frozen eval prompts (`eval/prompts.jsonl`); commit the file once built
- [ ] Fertility report on A1 `test.txt`
- [ ] Urdu corpus (near-dedup, decontamination)
- [ ] English replay (12M tokens)
- [ ] Mixtures: `u75_30M`, `u{50,75,90,100}_5M`, `val_ur`, `val_en`
- [ ] SFT dataset
- [ ] `tests/test_stage1.py` passes

### Stage 2: CPT (`python3 run.py stage2`)
- [ ] Calibration (see "Pending" above)
- [ ] Main CPT run `cpt-u75-30M`, with loss curves
- [ ] RQ1 ablations `abl-u50`, `abl-u75`, `abl-u90`, `abl-u100`
- [ ] RQ1 plot and table

### Stage 3: SFT (`python3 run.py stage3`)
- [ ] `sft-on-cpt`
- [ ] `sft-on-base` (RQ2 control, identical settings)
- [ ] SFT loss curves

### Stage 4: evaluation (`python3 run.py stage4`)
- [ ] Perplexity: Base, Instruct, CPT, both SFT models, ablations
- [ ] Generations (chat and few-shot) and automatic metrics
- [ ] LLM judge: pointwise and pairwise
- [ ] Judge spot check (15 items) and agreement rate
- [ ] Aggregate tables and figures (`work/results/report_tables.md`)
- [ ] RQ2 significance test

### Deliverables
- [ ] Upload the CPT model after Stage 2: `python3 run.py publish --hf-user <user>` (private)
- [ ] Upload both SFT models after Stage 3 (same command; already-uploaded models are updated)
- [ ] Re-run `publish` after Stage 4 so the model cards include the evaluation results
- [ ] Review the three model cards; at submission make the repos public (`publish --public`) and put the links in the README and report
- [ ] Gradio demo (`python3 run.py demo`); optional HF Space
- [ ] Failure-case analysis (forgetting, repetition, omissions, script errors)
- [ ] Report, 4–6 pages (data, method, results, RQ1, RQ2, failures, limitations; state the budgets and the training engine used)
- [ ] README results table and HF links
- [ ] Final reproducibility check and submission

## Notes

- FLORES+ is gated: accept its terms with the HF account you log in with, otherwise the translation prompts fall back to OPUS-100 (Quran-heavy).
- An earlier Stage 1 attempt on Colab didn't finish; Stage 1 starts fresh on the Mac.
- If calibration shows full fine-tuning is too slow, use `--lora` for every stage (RQ2 needs both SFT runs identical).
