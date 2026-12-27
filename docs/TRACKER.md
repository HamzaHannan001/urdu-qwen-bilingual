# Project tracker: Bilingual (Urdu–English) Qwen2.5-0.5B

CS 417, LLM Group 01 (Hamza, Junaid). Plan: [`PROJECT_PLAN.md`](PROJECT_PLAN.md).
Machine: Mac Studio, M1 Max, 32 GB, about 150 GB free (MPS backend). Budgets: fast plan.

Update this file whenever a task starts or finishes: move it between sections, tick it, and add the date.

## Done

- [x] Assignment 1 Urdu corpus: 655 MB, 237k docs, train/val/test on [Drive](https://drive.google.com/drive/folders/1t7yA6X2kbKrWQQKJ1jt-8OS-pPrxtR2T)
- [x] Project plan written (`docs/PROJECT_PLAN.md`)
- [x] Stage 1 code: fertility, near-dedup and decontamination, English replay, mixture builder, SFT builder, frozen eval prompts, tests
- [x] Stage 2 code: CPT (full or LoRA), benchmark mode, resume, loss curves, RQ1 plot and table
- [x] Stage 3 code: SFT in ChatML with assistant-only loss (SFT on CPT and SFT on base)
- [x] Stage 4 code: perplexity, generation, automatic metrics, LLM judge, aggregation, Hub upload, Gradio demo
- [x] LLM judge: free Gemini and Groq backends, plus OpenAI and Anthropic
- [x] CPU smoke tests of all four stages on a tiny model
- [x] Colab notebooks and `run_local.ps1` (Windows/CUDA fast plan)
- [x] OPUS-100 fallback when FLORES+ is gated
- [x] Repo on GitHub: HamzaHannan001/urdu-qwen-bilingual; plan and tracker in `docs/` (2026-12-27)
- [x] Decision: run every stage locally on the Mac Studio instead of Colab (2026-12-27)

## In progress

- [ ] Port to the Mac (MPS); see "Mac setup" below

## To do

### Mac setup
- [ ] MPS device and dtype selection in `train/config.py` and `eval/models.py` (both check only CUDA today)
- [ ] MPS device name and peak memory in the `train/cpt.py` and `train/sft.py` summaries; skip `torch.cuda.empty_cache()` on MPS in `eval/`
- [ ] `run_local.sh`: the macOS version of `run_local.ps1` (no bitsandbytes, `adamw_torch`, fp32, `PYTORCH_ENABLE_MPS_FALLBACK=1`)
- [ ] Python 3.12 venv, `pip install -r requirements.txt`; check `torch.backends.mps.is_available()`
- [ ] Download the A1 `train_data/` from Drive to the Mac
- [ ] Accept the FLORES+ terms on Hugging Face and run `huggingface-cli login`
- [ ] Set a judge key (`GEMINI_API_KEY` is free) and `HF_TOKEN`
- [ ] Smoke-test every stage on the Mac with tiny budgets

### Stage 1: data
- [ ] Fertility report on A1 `test.txt`
- [ ] Prepare the Urdu corpus (near-dedup, decontamination)
- [ ] Fetch the English replay (12M tokens)
- [ ] Build the mixtures: `u75_30M`, `u{50,75,90,100}_5M`, `val_ur`, `val_en`
- [ ] Build the SFT dataset; freeze the 60 eval prompts
- [ ] `pytest tests/test_stage1.py` passes

### Stage 2: CPT
- [ ] Benchmark tokens/s on the M1 Max; confirm the budgets (LoRA ablations if under 1k tok/s)
- [ ] Main CPT run `cpt-u75-30M`, with loss curves
- [ ] RQ1 ablations `abl-u50`, `abl-u75`, `abl-u90`, `abl-u100`
- [ ] RQ1 plot and table

### Stage 3: SFT
- [ ] `sft-on-cpt`
- [ ] `sft-on-base` (RQ2 control, identical settings)
- [ ] SFT loss curves

### Stage 4: evaluation
- [ ] Perplexity: Base, Instruct, CPT, both SFT models, ablations
- [ ] Generations (chat and few-shot) and automatic metrics
- [ ] LLM judge: pointwise and pairwise
- [ ] Judge spot check (15 items) and agreement rate
- [ ] Aggregate tables and figures (`report_tables.md`)
- [ ] RQ2 significance test

### Deliverables
- [ ] Push the 3 models to the HF Hub with model cards (`-urdu-cpt`, `-urdu-chat`, `-sft-direct`)
- [ ] Gradio demo running locally; optional HF Space
- [ ] Failure-case analysis (forgetting, repetition, omissions, script errors)
- [ ] Report, 4–6 pages (data, method, results, RQ1, RQ2, failures, limitations)
- [ ] README results table and HF links
- [ ] Final reproducibility check and submission

## Blocked / notes

- FLORES+ is gated: accept its terms with the HF account you log in with, otherwise the translation prompts fall back to OPUS-100 (Quran-heavy).
- An earlier Stage 1 attempt on Colab didn't finish; it restarts on the Mac.
