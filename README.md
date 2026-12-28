# Bilingual (Urdu–English) Qwen2.5-0.5B: CPT + SFT

CS 417 semester project, LLM Group 01. Plan: [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md). Progress: [`docs/TRACKER.md`](docs/TRACKER.md).

[Technical report (PDF)](docs/report/Qwen-Bilingual-Technical-Report.pdf) · [Editable report (Word)](docs/report/Qwen-Bilingual-Technical-Report.docx) · [Demo weights and access](#hugging-face-hub-model-weights-deliverable)

## Results from the Mac Studio

The 28 December 2026 experiment used 15M tokens for continual pre-training (CPT) and 6,400 conversations per supervised fine-tuning (SFT) run. Lower test perplexity means better prediction of held-out text. Higher judge scores indicate better answers.

| Model | Urdu perplexity | English perplexity (FineWeb) | Judge score / 10 |
|---|---:|---:|---:|
| CPT → SFT | 6.70 | 14.22 | 5.20 |
| Direct SFT | 8.95 | 14.17 | 4.96 |
| Qwen2.5-0.5B-Instruct | 12.05 | 14.07 | 5.32 |

CPT improved Urdu text prediction. The difference in answer scores was inconclusive across 60 prompts. The CPT → SFT model hit the output limit on 26 of 30 Urdu responses. Treat these checkpoints as research models.

**[Checkpoint 125 benchmark](docs/CHECKPOINT_125.md).** On the same 60 prompts, step 125 scored 5.81/10, Instruct 5.32 and base 4.92. Only one step-125 answer hit the limit. Its Urdu correctness remained low at 1.93/10. Checkpoint 125 is the final evaluated model. The controlled comparison uses step 100 for both arms. [Launch a local demo](demo/README.md) or [replay the experiments](docs/REPLAY.md).

**[Urdu follow-up](docs/URDU_FOLLOWUP.md).** After completing the 10,517-conversation schedule on the CPT arm, we compared five checkpoints. Step 125 led by two English answers. Training it on another 5,000 examples raised Urdu passes from 3 to 8 out of 48 and reduced English passes from 12 to 9 out of 24. Both models missed all eight fresh translations into Urdu. The matched results above are unchanged.

**[Conversation pilot](docs/CONVERSATION_PILOT.md).** An extra 1,500 examples raised short Urdu recall from 3/24 to 13/24 and English recall from 7/24 to 24/24. English factual answers fell from 9/10 to 5/10 and validation loss rose slightly. The original step 125 remains the benchmark reference.

**[Three-model demo](demo/README.md#three-model-demo).** The [6,000-example experiment](docs/BILINGUAL_BALANCE.md) started again from CPT. Step 150 opens first and answered 17/32 English and 1/32 Urdu questions correctly on the separate test. Step 225 did best on a narrower Urdu dialogue exercise. Original step 125 is the third tab. The new checkpoints have not taken the formal 60-prompt benchmark.

[Full results and charts](docs/RESULTS.md) · [Independent Evaluation](docs/RESULTS.md#independent-evaluation) · [Failure analysis](docs/RESULTS.md#failure-analysis) · [Artifact checksums](docs/experiment/checksums.sha256)

## Start here (new to the project)

1. **Clone** the repo on the training machine (the Mac Studio): `git clone https://github.com/HamzaHannan001/urdu-qwen-bilingual.git`
2. **Install Python 3.12** (python.org installer, or `brew install python@3.12`) and Git.
3. **Read** [`docs/TRACKER.md`](docs/TRACKER.md) top to bottom. It lists what is done, what is pending and in which order. The plan ([`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)) explains why.
4. From the checkout, run `python3.12 run.py setup` and `python3.12 run.py check`. The Mac should report `"kind": "mps"`. No accounts or training data are needed for setup.
5. Complete the Mac smoke checks in the tracker before starting the real stages.
6. Work on a feature branch. Include the relevant tracker updates, date, owner and measurements in the pull request. Keep `work/`, credentials and private data out of Git.

## Quick start

One script, `run.py`, runs every stage on the machine in front of you: macOS on Apple silicon (the project machine is a Mac Studio, M1 Max, 32 GB), Linux or Windows, with an NVIDIA GPU, an Apple GPU, or only a CPU. It needs only the standard library to start, and runs every step inside `.venv`.

### Set up the environment

Run these commands from the checkout on macOS. On other platforms use the command that selects Python 3.12.

```bash
python3.12 run.py setup
python3.12 run.py check
.venv/bin/python -m pytest -q tests
```

Setup creates or reuses `.venv`, installs PyTorch and project packages, checks dependency compatibility and detects the hardware. On macOS it installs the exact versions in [requirements-lock.txt](requirements-lock.txt), tested on Apple silicon with Python 3.12.11. The runner uses the environment automatically. For direct module commands below, activate it with `source .venv/bin/activate` and set `export HF_HOME="$PWD/work/hf_cache"`.

### Prepare and run an experiment

Allow about 40 GB of disk space. The first command below fetches the three Assignment 1 [text splits](https://drive.google.com/drive/folders/1t7yA6X2kbKrWQQKJ1jt-8OS-pPrxtR2T) into `work/train_data/` and checks their sizes and SHA-256 digests. Verified files are reused. If a local copy differs, it is preserved and the command stops. For Stage 1, accept the [FLORES+ terms](https://huggingface.co/datasets/openlanguagedata/flores_plus) with the Hugging Face account you use below. Read access is sufficient for data preparation.

```bash
python3.12 run.py download-a1-corpus
python3.12 run.py hf-login
python3.12 run.py stage1
python3.12 run.py stage2 --engine torch
python3.12 run.py stage3
python3.12 run.py stage4
```

- The downloader and Stage 1 both default to `<root>/train_data`. Use `--a1 <directory>` to share one corpus across different experiment roots. Keep the raw files outside version control.
- Check each stage before proceeding. Add `--dry-run` to preview commands. Stage 1 requires 60 frozen prompts. Choose `--translation-source opus` explicitly if the team adopts OPUS-100 instead of FLORES+.
- Stage 4 can send prompts, references and responses to the selected [judge](#judge-credentials). A run without a key reports incomplete judging.
- Repeat an interrupted command with the same inputs. For old outputs without provenance or changed inputs, use a fresh `--root <directory>` consistently across stages. Each root keeps a copy of the checkout's shared `eval/prompts.jsonl`.
- Use `python3.12 run.py demo` to start the demo. Model uploads are separate.

### Judge credentials

For external scoring, create a private `.env` beside `run.py` using [`.env.example`](.env.example) as a template. Fill in only the agreed provider's key. On macOS or Linux, use `chmod 600 .env`. Git ignores `.env`. Never put a real key in the example, logs or commits.

Both `python3.12 run.py stage4` and `python -m eval.judge` read single-line `NAME=value` entries from that checkout, independent of the working directory or `--root`. Quotes and comments are supported. Values are literal, with no shell expansion. Shell variables take precedence over the same name in the file, including explicitly empty values. Only the four listed judge keys are recognized. Training, mock scoring and spot checks need no key.

Stage 4 defaults to **OpenAI GPT-6.2 Sol**, medium reasoning effort, using the [Batch API](https://developers.openai.com/api/docs/guides/batch). Set `OPENAI_API_KEY` with access to Batch, Files and Chat Completions. Preview the commands offline with `python3.12 run.py stage4 --dry-run`. Use `--judge-backend mock` for offline scoring in a separate experiment root.

- Run `python3.12 run.py stage4` to submit two batches. Exit code 75 means results are pending. Repeat the same command later to collect them. Wait for both before reviewing the report. Successful judgments are reused. After a partial failure, inspect the batch before rerunning to submit only missing scores.
- Use `--direct` for synchronous OpenAI requests. Select another judge with `--judge-backend` and optionally `--judge-model`. Use a separate results directory when changing judges. The runner never switches providers based on what other keys are present.
- **USD 15 total for OpenAI judging per checkout.** Direct calls, batches, pilots and retries share `work/judge-spend.sqlite3`, even across different output roots. Preserve this file. The guard reserves a conservative input allowance plus 2,048 completion tokens per request including reasoning. It charges reported usage at [published rates](https://developers.openai.com/api/docs/pricing), keeps uncertain costs reserved and refuses unpriced OpenAI models. Check `eval/openai_budget.py` if rates change. Calls from other checkouts, other providers and unrelated API activity are outside this local guard.

### Experiment budgets

The default is `--budget standard`. Record the selected budget and actual packed token counts in the report.

| | Budget |
|---|---|
| Main CPT | 30M tokens, 75% Urdu / 25% English |
| RQ1 ablations | 4 Urdu ratios (50/75/90/100%) × 5M tokens |
| SFT (both RQ2 runs identical) | 15,000 conversations, 1 epoch |
| Perplexity | 200k tokens per dataset |

For a shorter experiment, `--budget balanced` uses 15M main tokens and 2.5M per RQ1 ratio. Use a separate root and keep both flags for later stages, including calibration and publication. With the A1 files already in `work/train_data`, start a fresh experiment with

```bash
python3.12 run.py stage1 --a1 work/train_data --root work/balanced --budget balanced
python3.12 run.py stage2 --root work/balanced --budget balanced --engine torch
```

The budget selects mixtures and the main checkpoint (`cpt-u75-15M`). It leaves hardware settings, SFT and evaluation budgets unchanged. Stage 1 records the budget in `data_inputs.json`. Older manifests without a budget use `standard`. Training, evaluation and Hub uploads check the selected budget against that manifest.

To repeat the measured Mac runs, use `--replay-mac` with `--budget balanced` for Stages 2 and 3 in a fresh root. This selects the recorded PyTorch settings and the matched 100-update training window. See [replay instructions](docs/REPLAY.md) for the continuation, checkpoint 125 and the separate 5,000-example recipe.

## Hugging Face Hub (model weights deliverable)

All three models are public and downloadable without a login. Checkpoint 125 is the final evaluated model. The demo opens with 150 and includes 225 for conversation experiments. Neither experimental variant took the formal 60-prompt benchmark. The [six-page report](docs/report/Qwen-Bilingual-Technical-Report.pdf) links to the same models on page 6.

| Demo tab | Hugging Face repository | Verified revision |
|---|---|---|
| Bilingual (default) | [qwen2.5-0.5b-urdu-bilingual-150](https://huggingface.co/junaidalam1177/qwen2.5-0.5b-urdu-bilingual-150) | `24311974` |
| Conversation | [qwen2.5-0.5b-urdu-conversation-225](https://huggingface.co/junaidalam1177/qwen2.5-0.5b-urdu-conversation-225) | `40d4e381` |
| Final evaluated model | [qwen2.5-0.5b-urdu-chat-125](https://huggingface.co/junaidalam1177/qwen2.5-0.5b-urdu-chat-125) | `fca0dd1c` |

Each repository includes standalone BF16 weights, a tokenizer, a chat template and a model card. We checked the uploaded files and reloaded each model for Urdu and English generation. The reported scores refer to the source checkpoints. Rounding to BF16 can change individual replies. See the [three-tab launch instructions](demo/README.md#three-model-demo).

### Publishing the matched experiment separately

`run.py publish` targets the main CPT export and the two matched SFT exports. Those weights remain local. The two SFT runs each used 6,400 conversations from the same 10,517-example pool. The publisher checks the training window against trainer state before generating the cards.

For authorized publication, use a token with permission to create and manage the destination repositories. Run `python3.12 run.py hf-login` and check the account before proceeding. Preview the three destinations with the chosen namespace.

```bash
python3.12 run.py publish --root work/sft6400 --budget balanced --hf-user YOUR_NAMESPACE --dry-run
```

Remove `--dry-run` to upload privately. For other experiments, use their matching root and budget. Repeating the upload after evaluation refreshes the cards. Check each card in `<root>/runs/<run>/final/README.md` for the actual training budget and limitations before using `--public`. See the [demo instructions](demo/README.md) for local and Hub models.

## Hardware: one code path, tuned per machine

- **Device layer (`train/device.py`).** Detects CUDA, Apple MPS or CPU and fills every hardware setting left as `auto` in the configs: precision (bf16/fp16 on CUDA, fp32 on MPS and CPU), optimizer (fused AdamW on CUDA, 8-bit AdamW on GPUs under 12 GB, plain AdamW elsewhere), per-device batch size and dataloader workers. Evaluation and the demo use the same layer (fp16 inference on Apple GPUs). Ops without a Metal kernel fall back to the CPU (`PYTORCH_ENABLE_MPS_FALLBACK=1`).
- **Calibration (`train/calibrate.py`).** Before the first CPT run, `run.py stage2` benchmarks PyTorch at increasing batch sizes (each trial in its own process, so running out of memory is harmless), keeps the fastest, and saves it to `work/hw_profile.json`. Training reads that profile; explicit config values always win. Re-run with `python3.12 run.py calibrate`.
- **MLX on Apple silicon** is experimental. PyTorch is the default for training and calibration. After the tracker checks pass, `calibrate --engine auto` can compare MLX against PyTorch and select MLX at a 1.5× speedup. Use `stage2 --engine auto` to follow that profile. A failed fresh MLX run can retry with PyTorch. Existing runs are preserved and a failure partway through RQ1 stops the comparison. Use `--no-calibrate` to ignore saved profiles and skip benchmarking.
- **The optimisation recipe never changes with the hardware.** The global batch is fixed (131k tokens for CPT, 64 conversations for SFT) and gradient accumulation absorbs whatever per-device batch the machine uses.
- `--lora` switches CPT and both SFT runs to LoRA (always PyTorch) if full fine-tuning is too slow; use it for all runs or none.

## Stage 1: data curation (implemented)

| Step | Script | Output |
|---|---|---|
| 1. Frozen eval set (60 prompts) | `data_prep/build_eval_prompts.py` | `eval/prompts.jsonl` (keep local pending redistribution review) |
| 2. Qwen tokenizer fertility and budgets | `data_prep/measure_fertility.py` | `data/reports/fertility.json` |
| 3. Urdu CPT corpus from A1 | `data_prep/prepare_urdu.py` | `data/urdu/{train,val,test}.jsonl.gz`, `prepare_stats.json` |
| 4. English replay and held-out set | `data_prep/fetch_english.py` | `data/english/{train,val,heldout}.jsonl.gz`, `fetch_stats.json` |
| 5. Packed CPT mixtures | `data_prep/build_mixture.py` | `data/mixtures/<name>/`, `val_ur/`, `val_en/` |
| 6. Bilingual SFT set | `data_prep/build_sft.py` + `configs/sft_sources.yaml` | `data/sft/{train,val}.jsonl`, `sft_stats.json` |

**Order matters:** step 1 comes first. Both CPT pools screen 13-word matches against the frozen prompts, A1 test, both XL-Sum test splits and the chosen translation benchmark. SFT screens the frozen prompts and A1 test.

### Commands

`python3.12 run.py stage1 --a1 <dir>` validates inputs and requires passing data checks before later stages can run. For separate experiments, the underlying modules can also run directly inside `.venv`.

If you prepared SFT data before the conversation fixes, rerun Stage 1 in a fresh `--root`. The runner reuses existing `sft_stats.json` outputs. The updated builder distinguishes No Robots conversations that share a prompt ID and rejects malformed turn sequences before deduplication.

```bash
python -m data_prep.build_eval_prompts                       # --translation-source opus if no FLORES access
python -m data_prep.measure_fertility --input $A1/test.txt --train-file $A1/train.txt --output work/data/reports/fertility.json
python -m data_prep.prepare_urdu --a1-dir $A1 --out work/data/urdu
python -m data_prep.fetch_english --out work/data/english --target-tokens 12e6 --a1-test $A1/test.txt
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
- **English replay:** FineWeb-Edu `sample-10BT` (edu score ≥ 3). A stable document ID hash separates training, validation and held-out perplexity sets.
- **Controlled ablations:** every mixture draws from one fixed document permutation per language. Different Urdu ratios therefore change only how many documents are taken, never which ones.
- **Answer-language rule:** the instruction language is the answer language. Translation prompts are written in the target language. Each SFT row and eval prompt stores `lang` / `expected_lang`, and the SFT filter drops rows whose answer is in the wrong language.
- **Same normalization everywhere:** A1 `normalize()` is applied to Urdu text in the SFT data and eval prompts. Apply it to demo input too.
- **SFT translation pairs come from Bactrian-X:** its English and Urdu prompts are aligned by id. Each direction uses disjoint ids, and none overlap the Bactrian ids used as general instructions. OPUS-100 en-ur is disabled because more than 55% of it is Quran translation. It remains only as a keyword-filtered fallback for the eval set if FLORES+ is unavailable.
- **SFT max length is 1,536 tokens.** Urdu costs about 3.07 Qwen tokens per word against 1.11 for the A1 tokenizer (measured on XL-Sum Urdu), so Urdu summarization articles are truncated to 220 words.
- **SFT language filter** uses `common.matches_sft_answer`. Urdu answers need at least 65% Arabic-script letters, so English names inside Urdu are allowed. Urdu prompts need at least 30%, so they can quote English text. English text must be essentially free of Arabic script.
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
- **Fixed global batch.** Both budgets target 131,072 tokens per main update and 65,536 per RQ1 update. Gradient accumulation depends on the per-device batch and device count.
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

**Optional Mac optimization.** With the pinned Qwen environment, the direct trainer accepts `--set assistant_logits_only=true`. This keeps every input token in the attention context and skips vocabulary projections at positions that do not contribute to the assistant loss. The option defaults to off. Apply identical overrides to both RQ2 runs and preserve them on resume.

The standard recipe below uses 15,000 examples per arm. The [Mac recovery run](docs/TRACKER.md#stage-3-sft-matched-mac-runs) used a 10,517-example pool, seed 42 and a 165-update cosine schedule. The local launcher stopped both arms at update 100 (6,400 conversations). Setting `max_train_examples=6400` changes the sample order and `max_steps=100` changes the schedule. The balanced flag only changes CPT.

**Mac run details.** Preview the matched commands with `python3.12 run.py stage3 --root work/replay --budget balanced --replay-mac --dry-run`. Both arms share [one configuration](configs/sft_matched.yaml). Only the starting model and run name differ.

The initial CPT arm ran out of memory at update 83. Recovery copied checkpoint 75 and its optimizer and scheduler to a separate root, `work/sft6400`. A local callback enabled non-reentrant activation checkpointing for both arms starting with update 76, cleared the MPS cache at update boundaries during recovery and the direct run, and requested evaluation, saving and stopping at update 100. The replay option reproduces these update boundaries from a fresh start. The final sample order and learning rates matched across arms. Check `trainer_state.json` and the local `training_window.json` for actual updates. The original `resolved_config.json` records the initial settings.

The [follow-up recipe and replay commands](docs/URDU_FOLLOWUP.md#evaluation-and-replay) use separate local roots, `work/sft10517` and `work/urdu5000`. Keep `work/sft6400` for RQ2 and publication. The three-tab demo uses separate checkpoint paths.

Design notes:
- **Loss on assistant tokens only, without trl.** `render_chatml` reproduces Qwen's ChatML template character for character (a test checks it), and character offsets mark the assistant spans. Labels cover each assistant reply and its closing `<|im_end|>`, so the model learns to stop. A plain `Trainer` keeps resume, callbacks and benchmarking identical to Stage 2 and avoids trl/transformers version conflicts.
- **RQ2 fairness by construction.** `sft_on_base.yaml` inherits from `sft_on_cpt.yaml` and changes only the starting model and the run name: same data, order, hyper-parameters and seed.
- **Standard recipe with a global batch of 64 conversations, 1 epoch over a fixed 15k-conversation subset, LR 2e-5 (cosine, 3% warmup).** Length-grouped sampling reduces padding (`group_by_length` on 4.x, `train_sampling_strategy` on 5.x). NEFTune is one flag (`neftune_noise_alpha=5`) for the optional ablation.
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

Preview the complete commands for all nine perplexity models, five response models, two pairwise comparisons and aggregation before submitting requests. From the checkout, choose the preview for your root.

```bash
# Standard experiment
python3.12 run.py stage4 --dry-run

# Completed Mac experiment, with local recovery outputs present
python3.12 run.py stage4 --root work/sft6400 --budget balanced --dry-run
```

Remove `--dry-run` to execute the selected pipeline. [Judge credentials and spending limits](#judge-credentials) apply. Results default to `work/results/`. The Mac experiment used `work/sft6400/results/`. The [results guide](docs/RESULTS.md#reproduction-and-artifact-access) covers regenerating the tables offline.

The judge produces a 15-item worksheet. Keep completed reviews outside the generated results folder. [Independent Evaluation](docs/RESULTS.md#independent-evaluation) describes the separate blinded check of those decisions. Launch the [demo](demo/README.md) separately.

Design notes:
- **Perplexity is computed over every token exactly once.** Windows of 1,024 tokens advance by 512, so each scored token has at least 512 tokens of context. Document separators are not scored, which makes bits per byte (NLL / ln 2 / UTF-8 bytes) exact and comparable with the A1 tokenizer analysis. A test checks the strided sum against a single forward pass.
- **One judge model for every run.** Record the model that served the judgments and keep settings fixed across comparisons. OpenAI uses strict JSON outputs. Model names are hidden from the judge, and pairwise comparisons run in both orders; only order-consistent preferences count as clean wins. The cache distinguishes judges, model identities, pair orders, rubrics and rendered messages. Use a fresh judge directory when changing providers or upgrading legacy scores.
- **ROUGE-L is our own.** `rouge_score`'s default tokenizer deletes non-ASCII characters and would score every Urdu summary as 0, so ROUGE-L is computed over Unicode word tokens instead.
- **Statistics:** results are reported as mean ± 95% bootstrap CI per task × language. RQ2 uses a paired bootstrap and a Wilcoxon signed-rank test over prompt-level scores. Failure candidates (code-switching, Roman Urdu, loops, truncation, low correctness, Arabic letter variants, English forgetting) are auto-flagged for manual annotation.
- **`--backend mock`** runs the whole judge pipeline offline, without API calls, for tests.

## Tests
Use a disposable directory for smoke tests. They download public datasets and reset some previous smoke outputs.
```bash
.venv/bin/python -m pytest -q tests/                              # unit tests (device layer, configs, ChatML, metrics, ...)
PY=.venv/bin/python bash tests/smoke_stage1.sh .smoke             # end-to-end on a fake 2k-doc corpus (CPU, small downloads)
PY=.venv/bin/python bash tests/smoke_stage2.sh .smoke             # tiny random Qwen2: CPT, resume, LoRA, benchmark, calibration
PY=.venv/bin/python bash tests/smoke_stage34.sh .smoke            # SFT, eval, mock judge, aggregation, model card
```
The smoke tests exercise MPS on Apple silicon. After all three scripts, run `.venv/bin/python -m pytest -q tests --work .smoke` to include every artifact check.

## Repository layout
```
run.py               one entry point: setup, stages 1-4, calibration, demo
configs/             CPT and SFT configs (hardware keys `auto`)
data_prep/           Stage 1: eval prompts, fertility, Urdu corpus, English replay, mixtures, SFT data
train/               device layer, calibration, CPT (PyTorch + MLX), SFT, loss curves, Hub upload
eval/                perplexity, generation, automatic metrics, LLM judge, aggregation
demo/                Gradio chat app (Hugging Face Space-ready)
tests/               unit tests and device smoke tests
docs/                project plan and progress tracker
work/                all outputs (data, runs, results, figures, hw_profile.json); not committed
```
On Windows, set `HF_DATASETS_CACHE` to a short path (e.g. `C:/hfds`). Otherwise the datasets lock-file names can exceed the 260-character path limit.
