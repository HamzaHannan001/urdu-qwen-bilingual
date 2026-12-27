# Bilingual (Urdu–English) Qwen2.5-0.5B: CPT + SFT

CS 417 semester project, LLM Group 01. Plan: [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md). Progress: [`docs/TRACKER.md`](docs/TRACKER.md).

## Start here (new to the project)

1. **Clone** the repo on the training machine (the Mac Studio): `git clone https://github.com/HamzaHannan001/urdu-qwen-bilingual.git`
2. **Install Python 3.12** (python.org installer, or `brew install python@3.12`) and Git.
3. **Read** [`docs/TRACKER.md`](docs/TRACKER.md) top to bottom. It lists what is done, what is pending and in which order. The plan ([`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)) explains why.
4. **Set up:** `python3 run.py setup`, then `python3 run.py check` (it should report `"kind": "mps"` on the Mac).
5. **Accounts** (see the tracker's setup sections): Hugging Face login with a write token and the FLORES+ terms accepted, a Gemini key, and the Assignment 1 `train_data/` downloaded from Drive.
6. **Work through the tracker's "Pending: needs the Mac" list first**, then the stages in order (Quick start below).
7. **Keep the tracker current:** tick items with the date and your name, and note measured numbers (calibration speed, run times) and anything that broke. Commit and push tracker updates with the code changes they describe:
   ```bash
   git pull                              # before starting work
   git add -A && git commit -m "<what changed>" && git push
   ```
   Never commit `work/` (data, checkpoints, results; it is git-ignored), `.env` files or API keys.

## Quick start

One script, `run.py`, runs every stage on the machine in front of you: macOS on Apple silicon (the project machine is a Mac Studio, M1 Max, 32 GB), Linux or Windows, with an NVIDIA GPU, an Apple GPU, or only a CPU. It needs only the standard library to start, and runs every step inside `.venv`.

**Prerequisites (once).**
1. Python 3.12 and Git. About **40 GB free** disk space.
2. The Assignment 1 data: download `train_data/` (`train.txt`, `val.txt`, `test.txt`) from [Google Drive](https://drive.google.com/drive/folders/1t7yA6X2kbKrWQQKJ1jt-8OS-pPrxtR2T).
3. Hugging Face: accept the FLORES+ terms at https://huggingface.co/datasets/openlanguagedata/flores_plus. Without them the eval set falls back to OPUS-100 translation prompts.
4. A free Gemini API key from https://aistudio.google.com for the LLM judge (Groq, OpenAI and Anthropic keys also work).

**Run** (from the repo folder):
```bash
python3 run.py setup                          # .venv, PyTorch for this hardware, packages, device check (~10 min)
.venv/bin/hf auth login                       # Hugging Face token (read access is enough)
export GEMINI_API_KEY=<your key>              # judge key (Windows PowerShell: $env:GEMINI_API_KEY="<key>")
python3 run.py all --a1 ~/data/train_data     # every stage; outputs go to ./work
```
- One stage at a time: `python3 run.py stage1 --a1 <dir>`, then `stage2`, `stage3`, `stage4`. `python3 run.py demo` starts the chat demo; `python3 run.py publish --hf-user <user>` uploads the models (see below).
- `python3 run.py check` shows the device and the settings training will use; `--dry-run` prints the commands without running them.
- After any interruption, re-run the same command: finished steps are skipped and training resumes from its last checkpoint.
- If the free judge quota runs out, re-run `stage4` later; finished judgements are cached.
- On macOS, `setup` installs the exact package versions in `requirements-lock.txt` when that file exists, so every run uses the same library versions.
- On a Mac, keep it awake during long runs: `caffeinate -dims python3 run.py all --a1 <dir>`.

**Budgets** (the adopted plan; state them in the report):

| | Budget |
|---|---|
| Main CPT | 30M tokens, 75% Urdu / 25% English |
| RQ1 ablations | 4 Urdu ratios (50/75/90/100%) × 5M tokens |
| SFT (both RQ2 runs identical) | 15,000 conversations, 1 epoch |
| Perplexity | 200k tokens per dataset |

## Hugging Face Hub (model weights deliverable)

Three models are published, each with a generated model card (data, hyper-parameters, evaluation, limitations). The weights are merged checkpoints in bf16 (about 1 GB each); LoRA runs are merged before saving.

| Repo | Model | Ready after |
|---|---|---|
| `<user>/qwen2.5-0.5b-urdu-cpt` | continual pre-training checkpoint (75% Urdu, 30M tokens) | Stage 2 |
| `<user>/qwen2.5-0.5b-urdu-chat` | final chat model: SFT on the CPT model | Stage 3 |
| `<user>/qwen2.5-0.5b-urdu-sft-direct` | RQ2 control: SFT on the base model | Stage 3 |

**One-time setup (can be done before training):**
1. Create a Hugging Face account, or an organization that both group members join. Its name is `<user>` above.
2. Create an access token with **write** permission: Settings → Access Tokens → New token → Write.
3. On the training machine: `.venv/bin/hf auth login` and paste the token. The same login also gives access to the gated FLORES+ dataset (accept its terms first).
4. Optional check: `.venv/bin/hf auth whoami` shows the account and its organizations.

**Upload:**
```bash
python3 run.py publish --hf-user <user>             # uploads every model that is trained so far (private repos)
python3 run.py publish --hf-user <user>             # re-run after stage4: refreshes the cards with the results
python3 run.py publish --hf-user <user> --public    # at submission: make the repos public
```
Repos are created automatically and stay private until `--public`. Review each card (`work/runs/<run>/final/README.md`) before making it public. To demo from the Hub, set `MODEL_ID=<user>/qwen2.5-0.5b-urdu-chat` (see `demo/README.md`).

## Hardware: one code path, tuned per machine

- **Device layer (`train/device.py`).** Detects CUDA, Apple MPS or CPU and fills every hardware setting left as `auto` in the configs: precision (bf16/fp16 on CUDA, fp32 on MPS and CPU), optimizer (fused AdamW on CUDA, 8-bit AdamW on GPUs under 12 GB, plain AdamW elsewhere), per-device batch size and dataloader workers. Evaluation and the demo use the same layer (fp16 inference on Apple GPUs). Ops without a Metal kernel fall back to the CPU (`PYTORCH_ENABLE_MPS_FALLBACK=1`).
- **Calibration (`train/calibrate.py`).** Before the first CPT run, `run.py stage2` benchmarks PyTorch at increasing batch sizes (each trial in its own process, so running out of memory is harmless), keeps the fastest, and saves it to `work/hw_profile.json`. Training reads that profile; explicit config values always win. Re-run with `python3 run.py calibrate`.
- **MLX engine on Apple silicon (`train/cpt_mlx.py`).** On a Mac with `mlx-lm` installed, calibration also benchmarks a CPT engine written on Apple's MLX framework and selects it only if it is at least 1.5× faster than PyTorch. It reads the same data and configs and writes the same outputs (Hugging Face weights, summaries, loss logs), so later stages don't care which engine ran. If an MLX run fails, `run.py` retries it with PyTorch. *Status: not yet verified on a Mac (see `docs/TRACKER.md`).*
- **The optimisation recipe never changes with the hardware.** The global batch is fixed (131k tokens for CPT, 64 conversations for SFT) and gradient accumulation absorbs whatever per-device batch the machine uses.
- `--lora` switches CPT and both SFT runs to LoRA (always PyTorch) if full fine-tuning is too slow; use it for all runs or none.

## Stage 1: data curation (implemented)

| Step | Script | Output |
|---|---|---|
| 1. Frozen eval set (60 prompts) | `data_prep/build_eval_prompts.py` | `eval/prompts.jsonl` (commit it) |
| 2. Qwen tokenizer fertility and budgets | `data_prep/measure_fertility.py` | `data/reports/fertility.json` |
| 3. Urdu CPT corpus from A1 | `data_prep/prepare_urdu.py` | `data/urdu/{train,val,test}.jsonl.gz`, `prepare_stats.json` |
| 4. English replay and held-out set | `data_prep/fetch_english.py` | `data/english/{train,heldout}.jsonl.gz`, `fetch_stats.json` |
| 5. Packed CPT mixtures | `data_prep/build_mixture.py` | `data/mixtures/<name>/`, `val_ur/`, `val_en/` |
| 6. Bilingual SFT set | `data_prep/build_sft.py` + `configs/sft_sources.yaml` | `data/sft/{train,val}.jsonl`, `sft_stats.json` |

**Order matters:** step 1 comes first. The eval prompts are the decontamination reference for steps 3, 4 and 6.

### Commands

`python3 run.py stage1 --a1 <dir>` runs these steps in order (each is skipped once its output exists). Run them directly inside `.venv` to change a setting:

```bash
python -m data_prep.build_eval_prompts                       # --translation-source opus if no FLORES access
python -m data_prep.measure_fertility --input $A1/test.txt --train-file $A1/train.txt --output work/data/reports/fertility.json
python -m data_prep.prepare_urdu --a1-dir $A1 --out work/data/urdu
python -m data_prep.fetch_english --out work/data/english --target-tokens 12e6
python -m data_prep.build_mixture --data-root work/data --build-val
python -m data_prep.build_mixture --data-root work/data --urdu-ratio 0.75 --total-tokens 30e6       # main CPT run
for r in 0.5 0.75 0.9 1.0; do                                                                     # RQ1 ablations
  python -m data_prep.build_mixture --data-root work/data --urdu-ratio $r --total-tokens 5e6
done
python -m data_prep.build_sft --out work/data/sft --a1-test $A1/test.txt
```

### Key design decisions
- **A1 corpus reused as-is.** A1 already did HTML removal, mojibake repair, NFC normalization, the Urdu letter fold, the language filter and exact dedup. Stage 1 adds the pieces A1 lacked: MinHash near-dedup (5-word shingles, Jaccard ≥ 0.8), removal of train documents that near-duplicate val/test documents, and 13-gram decontamination against the eval set.
- **A1 `val.txt` / `test.txt` are untouched.** `val` drives the CPT Urdu validation loss. `test` is the held-out Urdu PPL set for every model.
- **English replay:** FineWeb-Edu `sample-10BT` (edu score ≥ 3). The held-out English documents are chosen by an id hash, so they cannot overlap the training documents.
- **Controlled ablations:** every mixture draws from one fixed document permutation per language. Different Urdu ratios therefore change only how many documents are taken, never which ones.
- **Answer-language rule:** the instruction language is the answer language. Translation prompts are written in the target language. Each SFT row and eval prompt stores `lang` / `expected_lang`, and the SFT filter drops rows whose answer is in the wrong language.
- **Same normalization everywhere:** A1 `normalize()` is applied to Urdu text in the SFT data and eval prompts. Apply it to demo input too.
- **SFT translation pairs come from Bactrian-X:** its English and Urdu prompts are aligned by id. Each direction uses disjoint ids, and none overlap the Bactrian ids used as general instructions. OPUS-100 en-ur is disabled because more than 55% of it is Quran translation. It remains only as a keyword-filtered fallback for the eval set if FLORES+ is unavailable.
- **SFT max length is 1,536 tokens.** Urdu costs about 3.07 Qwen tokens per word against 1.11 for the A1 tokenizer (measured on XL-Sum Urdu), so Urdu summarization articles are truncated to 220 words.
- **SFT language filter** (`common.matches_lang`): Urdu answers need at least 50% Arabic-script letters, so English names inside Urdu are allowed. Urdu prompts need at least 30%, so they can quote English text. English text must be essentially free of Arabic script.
- **One system prompt** (`data_prep/common.py: SYSTEM_PROMPT`) is shared by the SFT data, evaluation and the demo.

## Stage 2: continual pre-training (implemented)

| Piece | File |
|---|---|
| Trainer script (full fine-tuning or LoRA, dual Urdu/English eval, auto-resume, benchmark mode) | `train/cpt.py` |
| MLX engine for Apple silicon (same inputs and outputs) | `train/cpt_mlx.py` |
| Device layer and calibration | `train/device.py`, `train/calibrate.py` |
| Configs | `configs/cpt_main.yaml` (75% Urdu, 30M tokens), `cpt_ablation.yaml` (RQ1, 5M tokens), `cpt_lora.yaml` (LoRA variant) |
| Loss curves and RQ1 PPL table | `train/plot_curves.py` |

```bash
python -m train.calibrate --data-root work/data --out work/hw_profile.json   # fastest settings for this machine
python -m train.cpt --config configs/cpt_main.yaml --data-root work/data --runs-root work/runs --benchmark 20
python -m train.cpt --config configs/cpt_main.yaml --data-root work/data --runs-root work/runs --profile work/hw_profile.json
python -m train.cpt --config configs/cpt_ablation.yaml --data-root work/data --runs-root work/runs --set train_dir=mixtures/u50_5M run_name=abl-u50
python -m train.plot_curves work/runs/abl-u* --out work/figures/rq1.png --rq1-table work/figures/rq1.md
```

Design notes:
- **Full fine-tuning is the default.** Weights, gradients and Adam state of the 0.5B model take about 8 GB; with gradient checkpointing it fits the M1 Max's 32 GB comfortably. The 151k-vocab logits, not the weights, set the batch-size limit, which calibration finds automatically.
- **LoRA (`--lora`) trains no embeddings.** Qwen2.5-0.5B ties its input and output embeddings. Training only the input copy through `modules_to_save` would silently untie them and break saving and merging. Full fine-tuning updates the shared matrix correctly.
- **Fixed global batch.** It is set as `tokens_per_step` (131k; 64k for the 5M-token ablations); gradient accumulation is derived from the per-device batch and device count, so every machine runs the same optimisation.
- **No masking of `<|endoftext|>`.** Qwen's pad token *is* its EOS token, so the stock LM collator would mask every document separator. `train.cpt.collate` copies the labels unchanged; the blocks are fully packed, so there is no padding.
- **Separate validation losses.** Urdu loss (A1 `val`) and English loss (held-out FineWeb-Edu) are logged separately, plus a step-0 evaluation, so each run records Urdu fluency before and after CPT and any English forgetting.
- **Restartable runs.** Runs resume from the newest checkpoint, and step-0 metrics are saved immediately, so an interruption costs at most `save_steps`. Only the newest checkpoint is kept, and it is deleted once `final/` is saved (bf16).
- **Works on transformers 4.46+ and 5.x.** Warmup is passed as integer steps because 5.x removed `warmup_ratio`.

## Stage 3: supervised fine-tuning (implemented)

| Piece | File |
|---|---|
| SFT trainer (ChatML, assistant-only loss, dual eval, auto-resume, benchmark mode) | `train/sft.py` |
| Configs | `configs/sft_on_cpt.yaml` (final model), `sft_on_base.yaml` (RQ2 control, inherits everything else), `sft_lora.yaml` (LoRA variant) |
| Hub upload with generated model card | `train/push_model.py` |

```bash
python -m train.sft --config configs/sft_on_cpt.yaml --data-root work/data --runs-root work/runs --set model_name_or_path=work/runs/cpt-u75-30M/final
python -m train.sft --config configs/sft_on_base.yaml --data-root work/data --runs-root work/runs
python -m train.plot_curves work/runs/sft-on-cpt work/runs/sft-on-base --out work/figures/sft_curves.png
```

Design notes:
- **Loss on assistant tokens only, without trl.** `render_chatml` reproduces Qwen's ChatML template character for character (a test checks it), and character offsets mark the assistant spans. Labels cover each assistant reply and its closing `<|im_end|>`, so the model learns to stop. A plain `Trainer` keeps resume, callbacks and benchmarking identical to Stage 2 and avoids trl/transformers version conflicts.
- **RQ2 fairness by construction.** `sft_on_base.yaml` inherits from `sft_on_cpt.yaml` and changes only the starting model and the run name: same data, order, hyper-parameters and seed.
- **Fixed global batch of 64 conversations, 1 epoch over a fixed 15k-conversation subset, LR 2e-5 (cosine, 3% warmup).** Length-grouped sampling reduces padding (`group_by_length` on 4.x, `train_sampling_strategy` on 5.x). NEFTune is one flag (`neftune_noise_alpha=5`) for the optional ablation.
- **Chat-ready checkpoint.** `final/` stops at `<|im_end|>` (generation config and tokenizer EOS), uses greedy decoding with repetition penalty 1.1, and `sft_summary.json` stores four sample replies for a quick check.

## Stage 4: evaluation, ablations and demo (implemented)

| Piece | File |
|---|---|
| Strided perplexity + bits/byte (Urdu A1 test, FineWeb held-out, wikitext-103) | `eval/perplexity.py` |
| Generation on the 60 frozen prompts (chat template, or few-shot for raw models) | `eval/generate.py` |
| Language match, chrF++, Unicode ROUGE-L, repetition/cut-off flags | `eval/auto_metrics.py` |
| LLM judge: rubric scores, pairwise both orders, spot-check sheet | `eval/judge.py` |
| Tables, figures, RQ1 trade-off, RQ2 significance, failure-case candidates | `eval/aggregate.py` |
| Gradio chat demo (streaming, RTL, Urdu normalisation; Space-ready) | `demo/app.py` |

```bash
python -m eval.perplexity --model base=Qwen/Qwen2.5-0.5B --model sft-on-cpt=work/runs/sft-on-cpt/final --out work/results/ppl \
    --dataset ur=work/data/urdu/test.jsonl.gz --dataset en_fineweb=work/data/english/heldout.jsonl.gz --dataset en_wikitext=hf:wikitext
python -m eval.generate --out work/results/generations --model sft-on-cpt=work/runs/sft-on-cpt/final --model instruct=Qwen/Qwen2.5-0.5B-Instruct
python -m eval.generate --out work/results/generations --model base=Qwen/Qwen2.5-0.5B --mode fewshot
python -m eval.auto_metrics --gens work/results/generations --out work/results/auto_metrics.json
python -m eval.judge pointwise --backend gemini --rpm 8 --models sft-on-cpt sft-on-base instruct --gens work/results/generations --out work/results/judge
python -m eval.judge pairwise --backend gemini --rpm 8 --pair sft-on-cpt:instruct --pair sft-on-cpt:sft-on-base --gens work/results/generations --out work/results/judge
python -m eval.judge spotcheck --n 15 --gens work/results/generations --out work/results/judge
python -m eval.aggregate --results work/results --rq1-models abl-u50 abl-u75 abl-u90 abl-u100
python demo/app.py --model work/runs/sft-on-cpt/final
```
`python3 run.py stage4` runs all of this. Everything writes to `work/results/`. Each step skips work already saved there, so an interrupted session resumes where it stopped.

Design notes:
- **Perplexity is computed over every token exactly once.** Windows of 1,024 tokens advance by 512, so each scored token has at least 512 tokens of context. Document separators are not scored, which makes bits per byte (NLL / ln 2 / UTF-8 bytes) exact and comparable with the A1 tokenizer analysis. A test checks the strided sum against a single forward pass.
- **One judge model for every run.** `run.py` uses the first key it finds: Gemini (`gemini-2.5-flash`, free tier, rate-limited to 8 requests/min), Groq (`llama-3.3-70b-versatile`), OpenAI (`gpt-4.1`) or Anthropic (`claude-opus-5-5`). Name the judge in the report and keep it fixed across models. Replies are constrained to a JSON schema (with a JSON-mode fallback). Model names are hidden from the judge, and pairwise comparisons run in both orders; only order-consistent preferences count as clean wins. Results are cached per (judge, prompt, response), so an interrupted run resumes, and each command prints token usage and an estimated cost.
- **ROUGE-L is our own.** `rouge_score`'s default tokenizer deletes non-ASCII characters and would score every Urdu summary as 0, so ROUGE-L is computed over Unicode word tokens instead.
- **Statistics:** results are reported as mean ± 95% bootstrap CI per task × language. RQ2 uses a paired bootstrap and a Wilcoxon signed-rank test over prompt-level scores. Failure candidates (code-switching, Roman Urdu, loops, truncation, low correctness, Arabic letter variants, English forgetting) are auto-flagged for manual annotation.
- **`--backend mock`** runs the whole judge pipeline offline, without API calls, for tests.

## Tests
```bash
.venv/bin/python -m pytest -q tests/                              # unit tests (device layer, configs, ChatML, metrics, ...)
PY=.venv/bin/python bash tests/smoke_stage1.sh .smoke             # end-to-end on a fake 2k-doc corpus (CPU, small downloads)
PY=.venv/bin/python bash tests/smoke_stage2.sh .smoke             # tiny random Qwen2: CPT, resume, LoRA, benchmark, calibration
PY=.venv/bin/python bash tests/smoke_stage34.sh .smoke            # SFT, eval, mock judge, aggregation, model card
```
The smoke tests run on any device, so on the Mac they also exercise MPS.

## Repository layout
```
run.py               one entry point: setup, stages 1-4, calibration, demo
configs/             CPT and SFT configs (hardware keys `auto`)
data_prep/           Stage 1: eval prompts, fertility, Urdu corpus, English replay, mixtures, SFT data
train/               device layer, calibration, CPT (PyTorch + MLX), SFT, loss curves, Hub upload
eval/                perplexity, generation, automatic metrics, LLM judge, aggregation
demo/                Gradio chat app (Hugging Face Space-ready)
tests/               unit tests and CPU smoke tests
docs/                project plan and progress tracker
work/                all outputs (data, runs, results, figures, hw_profile.json); not committed
```
On Windows, set `HF_DATASETS_CACHE` to a short path (e.g. `C:/hfds`). Otherwise the datasets lock-file names can exceed the 260-character path limit.
