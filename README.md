# Bilingual (Urdu–English) Qwen2.5-0.5B: CPT + SFT

CS 417 semester project, LLM Group 01. The full plan is in [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) and progress in [`docs/TRACKER.md`](docs/TRACKER.md) (the laptop fast plan below uses smaller token budgets than it does).

## Quick start: run everything on a Windows laptop GPU (fast plan)

`run_local.ps1` runs all four stages in order on one machine. Its settings target an 8 GB GPU
(RTX 4070 Laptop): one sequence per step with gradient accumulation, 8-bit AdamW, bf16 and
gradient checkpointing. It uses reduced token budgets to finish in roughly 6–8 hours of compute.

| | Fast plan (this script) | Full plan (notebooks) |
|---|---|---|
| Main CPT | 30M tokens, 75% Urdu | 100M tokens |
| RQ1 ablations | 4 ratios (50/75/90/100% Urdu) × 5M tokens | 6 ratios × 25M |
| SFT (both RQ2 runs identical) | 15,000 conversations, 1 epoch | all (~55k), 2 epochs |
| Perplexity | 200k tokens per dataset | 400k |

**Prerequisites (once).**
1. A recent NVIDIA driver, plus Python 3.12 from python.org (tick "Add python.exe to PATH") and Git.
2. Clone this repo onto a drive with **~80 GB free**.
3. Copy the Assignment 1 `train_data` folder (`train.txt`, `val.txt`, `test.txt`) onto the laptop.
4. Hugging Face: accept the FLORES+ terms at https://huggingface.co/datasets/openlanguagedata/flores_plus.
   Without them the script falls back to OPUS translation prompts.
5. A free Gemini API key from https://aistudio.google.com for the LLM judge.

**Run** (PowerShell, in the repo folder):
```powershell
Set-ExecutionPolicy -Scope Process Bypass        # allow this script in the current window
.\run_local.ps1 -Stage setup                     # venv, CUDA PyTorch, packages, GPU check (~10 min)
.\.venv\Scripts\hf.exe auth login                # paste a Hugging Face token (read access is enough)
$env:GEMINI_API_KEY = "<your key>"               # judge key, for this window
.\run_local.ps1 -A1 D:\data\train_data           # all stages; outputs go to .\work
```
- To run one stage at a time, add `-Stage stage1` (or `stage2`, `stage3`, `stage4`).
- To print the commands without running them, add `-DryRun`.
- After any interruption, re-run the same command. Finished steps are skipped and training resumes from its last checkpoint.
- If Stage 2 runs out of GPU memory, add `-Lora`. Use it for every stage, so the RQ2 runs stay identical.
- If the free Gemini quota runs out mid-judge, re-run `-Stage stage4` later. Finished judgements are cached.

Keep the laptop plugged in, on the best-performance power mode, with sleep turned off. State
the reduced budgets in the report.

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

### Run (Colab / Kaggle, from the repo root)

Use `notebooks/stage1_data.ipynb`, or run these commands directly. `A1` is the folder holding the Assignment 1 `train.txt`, `val.txt` and `test.txt` (the shared Drive `train_data/`: https://drive.google.com/drive/folders/1t7yA6X2kbKrWQQKJ1jt-8OS-pPrxtR2T).

```bash
pip install -r requirements.txt
huggingface-cli login            # FLORES+ is gated: accept its terms on the Hub first

python -m data_prep.build_eval_prompts                       # --translation-source opus if no FLORES access
python -m data_prep.measure_fertility --input $A1/test.txt --train-file $A1/train.txt \
       --a1-code-dir ../submission/submission/Code --a1-tokenizer ../submission/submission/Tokenizer/tokenizer.json
python -m data_prep.prepare_urdu --a1-dir $A1
python -m data_prep.fetch_english --target-tokens 40e6
python -m data_prep.build_mixture --build-val
python -m data_prep.build_mixture --urdu-ratio 0.75 --total-tokens 100e6          # main CPT run
for r in 0.5 0.7 0.8 0.9 1.0; do                                                  # RQ1 ablations
  python -m data_prep.build_mixture --urdu-ratio $r --total-tokens 25e6
done
python -m data_prep.build_mixture --urdu-ratio 0.75 --total-tokens 25e6           # 75% point at ablation budget
python -m data_prep.build_sft --a1-test $A1/test.txt
```

Set the token budgets (100M main, 25M ablation) from the fertility report and the measured GPU throughput.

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
| Configs | `configs/cpt_main.yaml` (75% Urdu, 100M tokens), `cpt_ablation.yaml` (RQ1, 25M tokens), `cpt_lora.yaml` (fallback) |
| Loss curves and RQ1 PPL table | `train/plot_curves.py` |
| GPU notebook | `notebooks/stage2_cpt.ipynb` |

```bash
python -m train.cpt --config configs/cpt_main.yaml --benchmark 20        # tokens/s, peak memory, hours per budget
python -m train.cpt --config configs/cpt_main.yaml --data-root data --runs-root runs
python -m train.cpt --config configs/cpt_ablation.yaml --set train_dir=mixtures/u50_25M run_name=abl-u50
python -m train.plot_curves runs/abl-u* --out figures/rq1.png --rq1-table figures/rq1.md
```

Design notes:
- **Full fine-tuning is the default.** A 0.5B model fits a 16 GB T4 with gradient checkpointing at a per-device batch of 4. The 151k-vocab logits, not the weights, set the memory limit. If memory runs out, use `optim=adamw_bnb_8bit` or `per_device_batch_size=2`.
- **LoRA is a fallback and trains no embeddings.** Qwen2.5-0.5B ties its input and output embeddings. Training only the input copy through `modules_to_save` would silently untie them and break saving and merging. Full fine-tuning updates the shared matrix correctly.
- **Fixed global batch.** It is set as `tokens_per_step` (131k); gradient accumulation is derived from the GPU count. The same config therefore gives the same optimisation on 1×T4, 2×T4 or an A100.
- **No masking of `<|endoftext|>`.** Qwen's pad token *is* its EOS token, so the stock LM collator would mask every document separator. `train.cpt.collate` copies the labels unchanged; the blocks are fully packed, so there is no padding.
- **Separate validation losses.** Urdu loss (A1 `val`) and English loss (held-out FineWeb-Edu) are logged separately, plus a step-0 evaluation, so each run records Urdu fluency before and after CPT and any English forgetting.
- **Restartable runs.** Runs resume from the newest checkpoint, and step-0 metrics are saved immediately. Point `--runs-root` at Drive and a disconnect costs at most `save_steps`.
- **Works on transformers 4.46+ and 5.x.** Warmup is passed as integer steps because 5.x removed `warmup_ratio`.

## Stage 3: supervised fine-tuning (implemented)

| Piece | File |
|---|---|
| SFT trainer (ChatML, assistant-only loss, dual eval, auto-resume, benchmark mode) | `train/sft.py` |
| Configs | `configs/sft_on_cpt.yaml` (final model), `sft_on_base.yaml` (RQ2 control, inherits everything else), `sft_lora.yaml` (fallback) |
| Hub upload with generated model card | `train/push_model.py` |
| GPU notebook | `notebooks/stage3_sft.ipynb` |

```bash
python -m train.sft --config configs/sft_on_cpt.yaml --set model_name_or_path=runs/cpt-u75-100M/final --benchmark 20
python -m train.sft --config configs/sft_on_cpt.yaml --set model_name_or_path=runs/cpt-u75-100M/final
python -m train.sft --config configs/sft_on_base.yaml
python -m train.plot_curves runs/sft-on-cpt runs/sft-on-base --out figures/sft_curves.png
```

Design notes:
- **Loss on assistant tokens only, without trl.** `render_chatml` reproduces Qwen's ChatML template character for character (a test checks it), and character offsets mark the assistant spans. Labels cover each assistant reply and its closing `<|im_end|>`, so the model learns to stop. A plain `Trainer` keeps resume, callbacks and benchmarking identical to Stage 2 and avoids trl/transformers version conflicts.
- **RQ2 fairness by construction.** `sft_on_base.yaml` inherits from `sft_on_cpt.yaml` and changes only the starting model and the run name: same data, order, hyper-parameters and seed.
- **Fixed global batch of 64 conversations, 2 epochs, LR 2e-5 (cosine, 3% warmup).** Length-grouped sampling reduces padding (`group_by_length` on 4.x, `train_sampling_strategy` on 5.x). NEFTune is one flag (`neftune_noise_alpha=5`) for the optional ablation.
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
| GPU notebook | `notebooks/stage4_eval.ipynb` |

```bash
python -m eval.perplexity --model base=Qwen/Qwen2.5-0.5B --model sft-on-cpt=runs/sft-on-cpt/final \
    --dataset ur=data/urdu/test.jsonl.gz --dataset en_fineweb=data/english/heldout.jsonl.gz --dataset en_wikitext=hf:wikitext
python -m eval.generate --model sft-on-cpt=runs/sft-on-cpt/final --model instruct=Qwen/Qwen2.5-0.5B-Instruct
python -m eval.generate --model base=Qwen/Qwen2.5-0.5B --mode fewshot
python -m eval.auto_metrics
python -m eval.judge pointwise --models sft-on-cpt sft-on-base instruct     # needs: ant auth login (or ANTHROPIC_API_KEY)
python -m eval.judge pairwise --pair sft-on-cpt:instruct --pair sft-on-cpt:sft-on-base
python -m eval.judge spotcheck --n 15
python -m eval.aggregate --rq1-models abl-u50 abl-u70 abl-u75 abl-u80 abl-u90 abl-u100
python demo/app.py --model runs/sft-on-cpt/final
```
Everything writes to `results/`. Each step skips work already saved there, so an interrupted session resumes where it stopped.

Design notes:
- **Perplexity is computed over every token exactly once.** Windows of 1,024 tokens advance by 512, so each scored token has at least 512 tokens of context. Document separators are not scored, which makes bits per byte (NLL / ln 2 / UTF-8 bytes) exact and comparable with the A1 tokenizer analysis. A test checks the strided sum against a single forward pass.
- **The judge is `claude-opus-5-5` for every run.** Its reply is constrained to a JSON schema (`output_config.format`), so no output parsing is needed. Model names are hidden from it, and pairwise comparisons run in both orders; only order-consistent preferences count as clean wins. Results are cached per (judge, prompt, response), and each command prints token usage and an estimated cost. Opus 5.5 does not accept a temperature setting, so there is no "temperature 0" option. A fixed model, a fixed rubric, the schema and the cache keep scores reproducible instead. Server-side refusal fallbacks are on; any judgement served by a fallback model is recorded in `served_by`. Pass `--no-fallbacks` to disable them.
- **ROUGE-L is our own.** `rouge_score`'s default tokenizer deletes non-ASCII characters and would score every Urdu summary as 0, so ROUGE-L is computed over Unicode word tokens instead.
- **Statistics:** results are reported as mean ± 95% bootstrap CI per task × language. RQ2 uses a paired bootstrap and a Wilcoxon signed-rank test over prompt-level scores. Failure candidates (code-switching, Roman Urdu, loops, truncation, low correctness, Arabic letter variants, English forgetting) are auto-flagged for manual annotation.
- **`--backend mock`** runs the whole judge pipeline offline, without API calls, for tests.

### Tests
```bash
python -m pytest -q tests/test_stage1.py tests/test_stage2.py tests/test_stage34.py   # unit tests
PY=python bash tests/smoke_stage1.sh .smoke               # end-to-end on a fake 2k-doc corpus (CPU, small downloads)
PY=python bash tests/smoke_stage2.sh .smoke               # tiny random Qwen2 on the smoke mixtures (CPU, ~3 min)
PY=python bash tests/smoke_stage34.sh .smoke              # SFT, eval, mock judge, aggregation, demo (CPU)
```
On Windows, set `HF_DATASETS_CACHE` to a short path (e.g. `C:/hfds`). Otherwise the datasets lock-file names can exceed the 260-character path limit.
