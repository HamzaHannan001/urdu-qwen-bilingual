# Project Planner: Bilingual (Urdu–English) Compact LM

**Course:** CS 417 Large Language Models (Dr. Naima Iltaf). **Group:** LLM Group 01 (Junaid Alam, Hamza bin Abdul Hannan)
**Base model:** `Qwen/Qwen2.5-0.5B`. **Baselines:** the same base model, untouched, and `Qwen/Qwen2.5-0.5B-Instruct`
**Pipeline:** Assignment 1 corpus → CPT (Urdu plus 20–30% English replay) → SFT (ChatML, bilingual) → Evaluation and ablations → Report, HF Hub, demo

**Compute:** one Mac Studio (Apple M1 Max, 32 GB unified memory, about 150 GB free). Training and generation run locally. Stage 4 uses an external judge for the scored evaluation.
**Progress:** [Tracker](TRACKER.md) · [Measured results](RESULTS.md) · [Independent Evaluation](RESULTS.md#independent-evaluation)

---

The [Mac replay commands](REPLAY.md) preserve the observed training windows. Use the [checkpoint 125 benchmark](CHECKPOINT_125.md) for the final evaluated model and retain the matched exports for RQ2. The [conversation pilot](CONVERSATION_PILOT.md) evaluates short follow-ups separately.

## 0. What Assignment 1 already gives us (from `submission/`)

**Assignment 1 data (Google Drive):** https://drive.google.com/drive/folders/1t7yA6X2kbKrWQQKJ1jt-8OS-pPrxtR2T. It holds `train_data/` (`train.txt`, `val.txt`, `test.txt`). Run `python3.12 run.py download-a1-corpus` to verify the three splits under `work/train_data/`. Stage 1 uses that directory by default.

### 0.1 Compute and how the code uses it
- **Machine:** Mac Studio, Apple M1 Max, 32 GB unified memory, about 150 GB free. The code is hardware-agnostic: the same commands run on CUDA, Apple MPS or CPU.
- **One entry point:** `run.py` (standard library only) creates `.venv`, installs the right PyTorch build, and runs stages 1–4, calibration and the demo. Re-running a command skips finished steps and resumes training from the last checkpoint.
- **Device layer (`train/device.py`):** hardware keys in the configs are `auto`. On the M1 Max they resolve to fp32 training (M1 has no fast bf16, and MPS mixed precision is fragile), plain AdamW (no CUDA, so no 8-bit Adam), no dataloader workers, and `PYTORCH_ENABLE_MPS_FALLBACK=1`. Inference (perplexity, generation, demo) runs in fp16 on the GPU. Finals are saved in bf16.
- **Calibration (`train/calibrate.py`):** before the first CPT run, short benchmarks at increasing per-device batch sizes pick the fastest that fits and save it to `work/hw_profile.json`. The global batch never changes; gradient accumulation absorbs the per-device batch.
- **MLX engine (`train/cpt_mlx.py`):** a CPT implementation on Apple's MLX framework with the same inputs and outputs as `train/cpt.py`. Calibration defaults to PyTorch. With `--engine auto`, MLX must be at least 1.5× faster for selection. It must be verified on the Mac before its results are used (tracker).
- **Throughput and time.** The M1 Max sustained about 944 tokens/s in a four-update full FP32 CPT benchmark with batch size 1 and gradient checkpointing off. Allow time for validation, saves and exports across all five runs. See the [tracker](TRACKER.md) for measurements and the selected budget.
- **Storage:** about 1 GB for the A1 corpus, a few GB for English replay, mixtures and SFT data, about 5 GB of Hugging Face cache, and about 6 GB for the one live checkpoint (deleted after the final save). Under 40 GB in total.

### 0.2 Budgets
| Run | Budget |
|---|---|
| Main CPT | 30 M tokens, 75% Urdu / 25% English, 1 epoch, global batch 131 k tokens |
| RQ1 ablations | 50 / 75 / 90 / 100% Urdu × 5 M tokens, global batch 65 k tokens, same recipe as the main run |
| SFT (RQ2: both runs) | fixed 15 k-conversation subset, 1 epoch, global batch 64 conversations |
| Perplexity | 200 k tokens per dataset |

These are the standard budgets. For the nine-hour Stage 2 window on 2026-12-27, use `--budget balanced` with 15 M main tokens and 2.5 M per RQ1 ratio. Keep global batch sizes, starting model, sampling procedure, validation sets and downstream budgets fixed. Compare ratios only within the same budget. Report the shorter training duration as a limitation for both RQ1 and the CPT starting point for RQ2.

The 28 December Stage 3 recovery retained the 10,517-example pool, seed 42, length grouping and 165-update cosine schedule. Both arms stopped after 100 updates of 64 conversations (6,400 per arm). The smaller sample, partial schedule and length-grouped order limit comparisons with the standard recipe. See the [recovery procedure](../README.md#stage-3-supervised-fine-tuning-implemented).

**Exploratory work after Stage 4.** The [Urdu follow-up](URDU_FOLLOWUP.md) completed the 10,517-conversation schedule on the CPT arm alone. Checkpoint 125 led the selection test. A further 5,000 conversations improved Urdu reading and arithmetic on fresh questions while English passes fell. Report these results separately because the direct SFT control stopped at 6,400.

| Asset (A1) | Where | Reuse in project |
|---|---|---|
| Cleaned Urdu corpus: 658.89 MB on disk including separators, 237,344 docs, 78.06 M words. Sources: Wikipedia, Wikisource, Urdu News 1M, CC-100 | [Drive `train_data/`](https://drive.google.com/drive/folders/1t7yA6X2kbKrWQQKJ1jt-8OS-pPrxtR2T): `train.txt`, `val.txt`, `test.txt` | **This is the CPT Urdu corpus.** It already has HTML stripped, mojibake repaired, NFC normalization, an Urdu letter-variant fold, a language filter, exact deduplication and repeated-line removal |
| Document-level 98/1/1 split (seed 417), docs separated by `<\|endoftext\|>` | same | `val.txt` is the CPT validation set (loss curves). **`test.txt` is the held-out Urdu PPL set.** Never train on it |
| `normalize.py` (NFC, ی/ک/ہ folding, ASCII digits, keeps ZWNJ) | `Code/normalize.py` | Use the same normalization on SFT Urdu data, eval prompts and **demo input**, so the model sees text in the form it was trained on |
| `clean_corpus.py` (mojibake fix, Urdu-hint filter, contact/PII regex, boilerplate regex, dedup) | `Code/clean_corpus.py` | Reuse its filters on the SFT Urdu data and on the English replay data |
| `corpus_io.text_chunks()` (streams docs split on EOT) | `Code/corpus_io.py` | Loader for building the HF `datasets` object from `train.txt` |
| Custom 50k byte-level BPE tokenizer | `Tokenizer/tokenizer.json` | **Not used for training.** Qwen needs its own 151k-vocab tokenizer, because swapping it would discard the pretrained embeddings. Reuse it in the report: compare Qwen's Urdu tokens/word with ours (1.109) and o200k (1.581) to explain the sequence-length cost |
| Data card and provenance evidence | `Data card/DATA_CARD.md` | Becomes the CPT dataset section of the final report, extended with the English replay and SFT data |

**Gaps to close, based on the A1 limitations:**
1. There is no near-duplicate removal yet. Add a MinHash-LSH pass (`datasketch`, 5-gram shingles, Jaccard ≥ 0.8). Mostly affects CC-100 and news.
2. News and web prose dominate the corpus. Accept this and document it. SFT adds conversational and instructional variety.
3. There is no English data. Add the replay buffer (§1.2).
4. Housekeeping in the A1 folder: the README says `Report/report.docx`, but the folder holds `report.pdf`. Strip `__MACOSX/` and `.DS_Store` before reusing anything in the repo.

---

## 1. Stage 1: Data curation and preprocessing

### 1.1 Urdu CPT corpus
- **Input:** A1 `train.txt` (646 MB) and `val.txt`.
- **Steps:**
  1. Stream documents with `text_chunks()`. Re-run `normalize()` as an idempotent check.
  2. Run MinHash near-duplicate removal and log how many documents and MB it removes.
  3. Run a decontamination pass. Drop any CPT document that shares a 13-gram with the eval prompts (§4.2), the A1 `test.txt` or the XL-Sum and FLORES test splits.
  4. **Measure Qwen tokenizer fertility** on `test.txt` (tokens per word). Every token budget below depends on it. Expect roughly 2.5–4 tokens per word against our 1.11, so the full corpus is about **200–300 M Qwen tokens**.
- **Output:** `data/cpt/urdu/{train,val}.jsonl` with fields `{"text", "source", "doc_id"}`.

### 1.2 English replay buffer (20–30%, required)
- **Source:** `HuggingFaceFW/fineweb-edu` (`sample-10BT`, streamed) as the main source, optionally mixed with `wikimedia/wikipedia` `20231101.en`.
- Take only as many tokens as the target ratio needs. The 30 M-token main run at 75:25 needs 7.5 M English tokens; 12 M are fetched so every mixture draws from the same pool.
- Apply light cleaning: length ≥ 200 chars, the contact/PII regex and exact deduplication.
- **Held-out English PPL set:** 2,000 FineWeb-Edu documents in a separate ID hash bucket, disjoint from replay and the 2,000 validation documents. Add the `wikitext-103` test split for comparability.

### 1.3 Mixture builder (`build_mixture.py`)
- The mixture builder takes `--urdu-ratio {0.5,0.75,0.9,1.0}` and `--total-tokens N`. The runner supplies the token counts from §0.2.
- The builder samples documents by Qwen token count to hit the ratio, shuffles with a fixed seed, then **packs** them into 1,024-token sequences. Documents are joined with `<|endoftext|>` (Qwen's EOS, ID 151643).
- It writes `data/cpt/mix_u{ratio}/` (Arrow) and a `stats.json` holding token counts per language and source. The report's dataset tables come from this file.

### 1.4 SFT dataset (bilingual instruction–response)
Build about **40–60 k conversations, around 55% Urdu and 45% English**; training uses a fixed 15 k subset (§0.2). First check that each dataset is still available on the Hub and confirm its licence.

| Purpose | Urdu candidates | English candidates |
|---|---|---|
| General instructions | `CohereForAI/aya_dataset` (filter `language == "Urdu"`), `CohereForAI/aya_collection_language_split` (Urdu subset), `MBZUAI/Bactrian-X` (`ur`) | `yahma/alpaca-cleaned`, `databricks/databricks-dolly-15k`, `HuggingFaceH4/no_robots` |
| Summarization | `csebuetnlp/xlsum` (urdu, **train split only**) | `xlsum` (english, train) |
| Translation | Bactrian-X aligned en/ur prompts as En→Ur pairs, with an Urdu instruction (OPUS-100 rejected: >55% Quran text) | the same alignment as Ur→En pairs, with an English instruction |

Processing steps:
1. Map every record to `messages=[{"role":"system"},{"role":"user"},{"role":"assistant"}]`. Use a short bilingual system prompt.
2. Run `normalize()` on all Urdu text.
3. **Language-consistency filter:** keep a pair only if the response language matches the prompt language. Translation tasks are the exception. Use `fasttext lid.176` or the Arabic-script ratio from `clean_corpus.py`.
4. Drop machine-translation junk: responses with an Arabic-script ratio under 0.65 in Urdu rows, repeated n-grams, or empty or truncated outputs.
5. Deduplicate prompts. Decontaminate against the eval prompt set.
6. Split 95/5 into train/val. Record the stats per source, language and task.

---

## 2. Stage 2: Continual pre-training (CPT)

### 2.1 Training method
- `transformers` `Trainer` (or `trl.SFTTrainer` with `dataset_text_field` and packing), causal LM objective, packed 1,024-token blocks.
- **Method: full fine-tuning.** The 0.5B model takes about 8 GB of weights, grads and Adam state, plus activations with gradient checkpointing on, well within the M1 Max's 32 GB. It adapts the Urdu embeddings best.
- **LoRA option (`--lora`):** `r=64, alpha=128, dropout=0.05` on all linear layers, with **embeddings frozen**. Qwen2.5-0.5B ties its input and output embeddings, and `modules_to_save` would untie them. Used only if calibration shows full fine-tuning is too slow, and then for every run. QLoRA is unnecessary at 0.5B.
- The main run uses **75% Urdu and 25% English** for one epoch, with 30 M tokens on standard or 15 M on balanced.

| Hyper-parameter | Full fine-tuning | LoRA |
|---|---|---|
| LR / schedule | 3e-5, cosine to 10% of peak, 2% warmup | 2e-4, cosine, 2% warmup |
| Effective batch | 128 seq × 1,024 tok ≈ 131 k tok/step (per-device batch from calibration; accumulation derived) | same |
| Precision | fp32 on the M1 Max (`auto`: bf16/fp16 on CUDA GPUs) | same |
| Weight decay / clip | 0.1 / 1.0 | 0.0 / 1.0 |
| Eval / save | every 50 steps on A1 `val.txt` plus the English val slice (ablations: eval 20, save 40) | same |

- **Monitoring:** log to Weights & Biases or TensorBoard. Track train loss, Urdu val loss and English val loss **as separate curves**. A rising English curve shows catastrophic forgetting directly.
- The runner exports `cpt-u75-30M/final` or `cpt-u75-15M/final` under the selected root's `runs/` directory. Hub publication is separate.

### 2.2 Calibration before training
`run.py stage2` runs `train.calibrate` once: about ten optimizer steps per per-device batch size (also MLX when requested), each in its own process. The fastest setting goes to `work/hw_profile.json`, and every training run reads it. The measured tokens/s also projects the run time; if the 30 M-token run would exceed about 8 hours, switch to `--lora` or reduce the budget before starting. Runs resume from the newest checkpoint, so a sleep or restart costs at most `save_steps`.

---

## 3. Stage 3: Supervised fine-tuning (SFT)

- `train/sft.py`, built on HF `Trainer` (implemented; trl was not used, to avoid trl/transformers version conflicts). The **ChatML** text is rendered exactly as Qwen's own template renders it; a test checks this.
- **Loss on assistant tokens only.** Labels come from character offsets of the assistant spans and include the closing `<|im_end|>`. The saved model stops at `<|im_end|>`, which is both its generation EOS and its tokenizer EOS.
- The Mac runs used `assistant_logits_only=true` to compute vocabulary scores at supervised prediction positions while retaining the whole input for attention. Tiny Qwen tests compare loss and gradients against full projection.
- Standard hyper-parameters: max length 1,536 (Urdu ≈ 3.07 Qwen tokens per word), **1 epoch over a fixed 15 k-conversation subset** (same subset and seed for both RQ2 runs), **LR 2e-5** for full fine-tuning or 1e-4 for LoRA (`r=32`), cosine schedule, 3% warmup, effective batch 64 conversations, length-grouped batches. NEFTune α=5 is an optional ablation.
- **Two SFT runs, needed for RQ2. Identical data, hyper-parameters and seed:**
  1. `sft-on-cpt`: CPT checkpoint followed by SFT. This is **the final model**.
  2. `sft-on-base`: the original `Qwen2.5-0.5B` followed by SFT. This is the direct-SFT control.
- Publish the two full SFT exports to the Hub after the namespace and model cards are approved. Use the matched 6,400-example exports for RQ2. Keep the pilot, continuation and Urdu follow-up separate.

---

## 4. Stage 4: Evaluation and ablations

### 4.1 Perplexity (required)
- Compute token-level PPL with a strided sliding window (1,024 context, stride 512) on:
  - **Urdu:** the A1 `test.txt` (2,373 docs, never trained on).
  - **English:** the held-out FineWeb-edu slice and the WikiText-103 test split. This English PPL is the forgetting measure for RQ1.
- Models: Base, CPT (each mix), SFT-on-CPT, SFT-on-base and Instruct. The Mac run capped each test set at 200k tokens, scoring a prefix of complete documents. See [actual coverage](RESULTS.md#test-perplexity-and-bits-per-byte).
- All models share the Qwen tokenizer, so token-level PPL is directly comparable. Also report **bits per byte**, which is also comparable to the A1 tokenizer analysis.

### 4.2 LLM-as-a-Judge (required, 50+ prompts)
- **Prompt set: 60 prompts**, hand-curated and frozen before any training, in `eval/prompts.jsonl`:

| Task | Urdu prompts | English prompts |
|---|---|---|
| QA (factual and reasoning) | 10 | 10 |
| Summarization (XL-Sum **test** articles, truncated) | 10 | 10 |
| Translation | 10 (Ur→En) | 10 (En→Ur), taken from FLORES-200 devtest `urd_Arab` |

FLORES+ is gated on Hugging Face: accept its terms before Stage 1. The Mac run used FLORES+. OPUS-100 is a separate option selected with `--translation-source opus`. Changing the source requires freezing a new evaluation set before data preparation.

- Generation settings, identical for all models: chat template applied (none for the raw base model, which gets a few-shot prompt instead), greedy decoding, `max_new_tokens=512`, `repetition_penalty=1.1`.
- **Judge.** Use OpenAI GPT-6.2 Sol with medium reasoning effort, strict JSON and the same rubric for every model. Batch the 300 pointwise and 240 pairwise judgments. Keep cumulative evaluation spending within USD 15, including pilots and retries.
  - Rubric, each criterion scored 1–10: **correctness/faithfulness**, **fluency** in the target language, **instruction following** and **language consistency** (a reply in Urdu to an Urdu prompt scores full marks; a code-switched or English reply is penalized).
  - The judge returns JSON with scores and a one-line rationale.
  - Bias controls: the model identity is hidden, the order is randomized, and the judge also does a pairwise comparison of the final model against Instruct with both orderings.
- **Automatic side metrics:** the language-match rate (script ratio or LID on responses), chrF++ for translation (`sacrebleu`) and ROUGE-L for summarization.
- Report the mean ± 95% bootstrap CI per task and language. The planned manual spot check covers 15 decisions. The separate [Independent Evaluation](RESULTS.md#independent-evaluation) used GPT-6.3 Astra (High) to score the same sample blind, then compare judgments. Report the two reviews separately.

### 4.3 Required experiment, RQ1: Urdu proportion against English retention
- **Controlled variable:** the Urdu share in CPT, at **50 / 75 / 90 / 100%** (75% is also the main run's ratio).
- Hold the token count (5 M each on standard or 2.5 M each on balanced), hyperparameters, seed and training method fixed across all four ratios.
- **Measures:** Urdu PPL (A1 test), English PPL (FineWeb/wikitext), and optionally 0-shot English `lm-eval-harness` (ARC-Easy, HellaSwag subsets) and Urdu Belebele (`urd_Arab`).
- **Deliverables:** a two-axis plot of Urdu PPL against English PPL across the ratios, a table and a stated conclusion that justifies the 75:25 choice. If a ratio in the 20–30% English window dominates, pick that one.

### 4.4 Required experiment, RQ2: CPT then SFT, against direct SFT
- Compare `sft-on-cpt` with `sft-on-base`. The SFT data, hyper-parameters and seed are identical, so CPT is the only difference.
- **Measures:** judge scores per task and language, the pairwise win rate, the language-match rate, chrF++/ROUGE and Urdu PPL.
- Include Qwen2.5-0.5B-Instruct as the external reference point.
- Add a significance check: a paired bootstrap, or a Wilcoxon test over the 60 prompt-level scores.

### 4.5 Failure-case analysis (required for the report)
The [failure analysis](RESULTS.md#failure-analysis) documents ten selected examples and the limits of the script check. The report should cover
- hallucinated facts
- code-switching, i.e. an English reply to an Urdu prompt or Roman Urdu output
- English forgetting, i.e. worse English answers after CPT than the base model gives
- repetition loops
- translation omissions
- formatting and script errors (ی/ي mixing, digits)

---

## 5. Deliverables and repository layout

```
urdu-qwen-bilingual/
├── run.py                  # one entry point: setup, stages 1-4, calibration, demo
├── README.md               # setup, exact commands, HF links, results table
├── requirements.txt
├── configs/                # cpt_main, cpt_ablation, cpt_lora, sft_on_cpt, sft_on_base, sft_lora, sft_sources
├── data_prep/              # eval prompts, fertility, Urdu corpus (near-dedup, decontamination),
│                           # English replay, mixture builder, SFT builder; A1 normalize() reused
├── train/
│   ├── device.py           # hardware detection and per-device settings
│   ├── calibrate.py        # fastest batch size / engine -> work/hw_profile.json
│   ├── cpt.py, cpt_mlx.py  # CPT on PyTorch (full or LoRA) and on MLX (Apple silicon)
│   ├── sft.py              # ChatML SFT, assistant-only loss
│   └── plot_curves.py, push_model.py
├── eval/
│   ├── prompts.jsonl       # 60 frozen prompts
│   ├── perplexity.py, generate.py, judge.py, auto_metrics.py
│   └── aggregate.py        # tables and plots for the report
├── demo/app.py             # Gradio bilingual chat (also deployable as an HF Space)
├── tests/                  # unit tests and CPU smoke tests
├── docs/                   # this plan and the tracker
└── work/                   # outputs: data, runs, results, figures (not committed)
```

The table records the original plan. The [final report](report/Qwen-Bilingual-Technical-Report.pdf) and [tracker](TRACKER.md#deliverables) document the actual release. The public release includes final checkpoint 125 and experimental checkpoints 150 and 225. The matched research exports remain local.

| # | Deliverable | Definition of done |
|---|---|---|
| 1 | Code repository | One command per stage; seeds fixed; `README` reproduces every table |
| 2 | Model weights on HF Hub | `qwen2.5-0.5b-urdu-cpt`, `...-urdu-chat` (final), `...-sft-direct` (RQ2 control), each with a model card (data, hyper-parameters, eval, limitations) |
| 3 | Technical report, 4–6 pages | Dataset statistics, hyper-parameters, loss curves, PPL table, judge results, RQ1/RQ2 answers with evidence, failure cases |
| 4 | Live demo | Gradio `ChatInterface`, streaming, `normalize()` on Urdu input, RTL rendering (`dir="auto"`), example prompts in both languages |

**Report outline (about 5 pages):**
1. Introduction
2. Data (A1 corpus summary, English replay, SFT mix, stats tables)
3. Method (CPT, SFT, hyper-parameter table)
4. Results (loss curves, PPL table, judge table)
5. Ablations (RQ1 plot, RQ2 table and significance)
6. Failure analysis
7. Limitations and ethics
8. Conclusion

---

## 6. Timeline (relative weeks; align with the course deadline)

| Week | Work | Owner |
|---|---|---|
| 1 | Repo skeleton; port A1 cleaning code; Qwen fertility measurement; near-dedup and decontamination; English replay fetch; mixture builder; **freeze the 60 eval prompts** | Junaid: data · Hamza: eval prompts, PPL script |
| 2 | Calibration; launch main CPT (75:25); baseline PPL and judge runs for Base and Instruct | Hamza: CPT · Junaid: SFT data build |
| 3 | RQ1 ablation runs (4 mixes × 5 M tokens, overnight on the Mac); finish the SFT dataset | Hamza: runs · Junaid: SFT data |
| 4 | SFT on CPT and SFT on base (RQ2); push to the Hub | Hamza: training · Junaid: judge pipeline |
| 5 | Full evaluation, aggregation, plots, failure-case mining; Gradio demo and HF Space | Junaid: eval · Hamza: demo |
| 6 | Report writing, README and model cards, dry-run of the demo, final reproducibility check | Both |

**Risks and mitigations**
- **Compute limits.** One Mac Studio, no CUDA. Budgets are sized to it (§0.2); long jobs run overnight with `caffeinate`, rely on checkpoint resume, and switch to LoRA (all runs) if calibration is slow.
- **MPS gaps.** An op without an MPS kernel would stop training; `PYTORCH_ENABLE_MPS_FALLBACK=1` (set by the code) runs it on the CPU. Run the smoke tests on the Mac before the real runs.
- **MLX engine unverified.** PyTorch is the default. Preserve existing MLX runs on failure and keep every RQ1 run on the same engine. Check its loss curves against a short PyTorch run before relying on it.
- **Urdu SFT data quality.** This is mostly machine-translated data. Filter hard, keep the Aya human-written portion and favour quality over size.
- **Judge bias toward English or longer answers.** Hide model identity, randomize order, run pairwise comparisons in both orderings and spot-check by hand.
- **English forgetting larger than expected.** Raise the replay to 30% for the final model and justify it with the RQ1 curve.

---

## 7. Requirement traceability (PDF to plan)

| PDF requirement | Plan section |
|---|---|
| Clean, deduplicate and normalize the A1 Urdu corpus (HTML, noise, malformed Unicode) | §0 (already done in A1) and §1.1 (near-dedup, decontamination) |
| 20–30% English replay (FineWeb/Wikipedia) | §1.2, §1.3 |
| Bilingual SFT set (open Urdu plus English instructions) | §1.4 |
| CPT of Qwen2.5-0.5B, next-token objective, LoRA/QLoRA or full fine-tuning, train/val loss curves | §2 |
| SFT with ChatML, turn-taking, language consistency | §3 |
| Benchmark against Base and Instruct | §4.1, §4.2 |
| PPL on held-out Urdu before and after CPT | §4.1 (A1 `test.txt`) |
| LLM-as-a-Judge, 50+ bilingual prompts (QA, summarization, translation) | §4.2 (60 prompts) |
| RQ1: Urdu proportion against English performance | §4.3 |
| RQ2: CPT then SFT, against direct SFT | §4.4 |
| Code repo (transformers/peft/trl) | §5 |
| HF Hub weights | §5 |
| 4–6 page report with failure-case analysis | §4.5, §5 |
| Gradio/Streamlit demo | §5 |

## 8. Decisions to confirm before week 1
1. ~~**Compute.**~~ Decided: Mac Studio M1 Max (32 GB), full fine-tuning at the §0.2 budgets.
2. **Judge model.** GPT-6.2 Sol via Batch API, 540 judgments (§4.2).
3. **Course deadline**, to pin the week numbers above to real dates.
4. HF organization or username for the Hub repos and Space.
