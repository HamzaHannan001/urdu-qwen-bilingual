# Urdu follow-up experiments · 28 December 2026

**Keep checkpoint 125 as the bilingual reference for further experiments.** An extra 5,000 examples helped on short Urdu passages and arithmetic. English accuracy fell on both question sets and translation remained weak. The [matched RQ2 comparison](RESULTS.md#rq2--does-cpt-improve-the-chat-model) still uses 6,400 conversations per arm. Only the CPT → SFT arm received the extra training described here.

We subsequently [evaluated step 125 against base and Instruct](CHECKPOINT_125.md) on the original benchmark. The [training recipes](REPLAY.md) now cover the matched prefix, continuation and additional Urdu run. The later [conversation pilot](CONVERSATION_PILOT.md) restarted from the original step 125 with 1,500 examples.

## Completing the original schedule

We resumed a copy of checkpoint 75 with its optimizer, scheduler and random state on the M1 Max at revision `1e9b502`. We kept seed 42, length grouping, the 165-update cosine schedule and a batch of 64 (21 in the last update). From update 76 we used non-reentrant activation checkpointing and cleared the MPS cache at update boundaries. Replaying updates 76–100 reproduced the batch hashes and learning rates. Loss and gradient norm differences stayed below 0.000012 and 0.00055 respectively.

Training finished at 165 updates with 10,517 conversations (6,172 Urdu and 4,345 English) and 4,286,197 tokens in total. The [earlier pilot](RESULTS.md#follow-up-urdu-pilot) used a separate copy of checkpoint 75.

| Export comparison | Matched step 100 | Completed step 165 |
|---|---:|---:|
| SFT validation perplexity, Urdu / English | 5.23 / 8.20 | 4.63 / 7.68 |
| Urdu cutoffs on the original 30 prompts | 26 | 10 |
| Urdu repetition flags on those prompts | 19 | 8 |
| Translation chrF++ into Urdu / English | 7.22 / 20.88 | 18.79 / 26.31 |
| Passes on the pilot questions, Urdu / English | 0/40 / 4/8 | 0/40 / 3/8 |

The model finished more answers, but still failed all 40 reused Urdu questions. Lower validation perplexity measures how well it predicts the next token given the reference text. Generating an entire correct answer is a separate test.

## Selecting a checkpoint

We compared five raw checkpoints on 72 new questions, six per task in each language. We ranked by total passes, breaking ties by fewer cutoffs, then fewer repetition flags. The original 60 Stage 4 prompts supplied secondary automatic metrics. These two sets account for 660 generations.

| Step | Urdu / 36 | English / 36 | Total / 72 | Cutoffs / 72 | Repetition / 72 | Original chrF++ into Urdu / English |
|---:|---:|---:|---:|---:|---:|---:|
| 75 | 3 | 16 | 19 | 3 | 3 | 12.12 / 21.76 |
| 100 | 0 | 10 | 10 | 37 | 19 | 6.02 / 20.67 |
| **125** | **3** | **18** | **21** | **2** | **1** | 14.33 / 21.13 |
| 150 | 2 | 15 | 17 | 12 | 5 | 17.74 / 25.73 |
| 165 | 2 | 15 | 17 | 10 | 6 | 18.12 / 26.36 |

Step 125 led step 75 by two English passes and tied it in Urdu. Step 165 had the best reference overlap for translation. All five missed every translation on the selection set. The small lead supports trying step 125 next, with considerable uncertainty about the broader ranking.

## Training from checkpoint 125

We froze a second 72-question test and rubric before assembling the data. The 5,000 unique normalized user prompts had 3,916 Urdu and 1,084 English targets. Selection used seed 417125.

| Source | Examples | Preparation |
|---|---:|---|
| [Tatoeba via ManyThings](https://www.manythings.org/anki/urd-eng.zip) | 1,168 | 584 sentence pairs in both directions. Contributor IDs and credits are retained locally under [CC BY 2.0 France](https://creativecommons.org/licenses/by/2.0/fr/). |
| [UQA train](https://huggingface.co/datasets/uqa/UQA) | 1,086 | Answerable translated SQuAD questions with the sentence containing the verified answer span. [Arif et al.](https://aclanthology.org/2024.lrec-main.1497/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |
| [Unicode CLDR 47](https://github.com/unicode-org/cldr/tree/release-47/common) | 246 | Aligned English and Urdu labels. The Unicode notice accompanies the local source files. |
| Generated exercises | 1,500 | 600 language, 455 arithmetic and time, 445 reading. Includes agent-written examples and template variations. |
| Existing Urdu training split | 500 | 81 Aya, 300 Urdu News headlines with boilerplate removed, 119 XL-Sum. |
| Existing English training split | 500 | 475 No Robots and 25 XL-Sum for retention. |

Screening covered duplicate prompts, protected 13-word spans, similar questions, language and script, repeated text, target frequency and token limits. Model reviewers checked candidate translations, UQA entries and generated language exercises. Related formats, translation errors and prior exposure remain possible. No human validation took place.

We initialized from the original step 125 weights with a fresh AdamW optimizer. Full FP32 fine-tuning used one randomly shuffled epoch, seed 42, a 768-token limit, batch one, accumulation 20, non-reentrant activation checkpointing and a cosine schedule with 15 warmup steps and peak learning rate 0.000012. All 250 updates had finite logged losses and gradient norms. Assistant-only loss covered 106,739 of 1,049,668 tokens.

### Fresh test

| Task | Urdu before / 8 | Urdu after / 8 | English before / 4 | English after / 4 |
|---|---:|---:|---:|---:|
| Facts | 0 | 0 | 4 | 2 |
| Reading | 2 | 5 | 2 | 2 |
| Arithmetic | 1 | 3 | 4 | 4 |
| Following instructions | 0 | 0 | 1 | 1 |
| Translation | 0 | 0 | 0 | 0 |
| Summary | 0 | 0 | 1 | 0 |
| **Total** | **3/48** | **8/48** | **12/24** | **9/24** |

Urdu gained five passes and lost none (two-sided exact McNemar p = 0.0625). English gained two and lost five (p = 0.4531). The sample is small and contains twice as many Urdu questions as English. Training examples, sampling, batch size and the optimizer schedule changed together, so the gains cannot be attributed to a single source.

### Earlier questions and validation

The midpoint is update 125 **of the new run**, after 2,500 additional examples. Only the original checkpoint and final export saw the fresh test. Together the fresh, earlier and original benchmark comparisons used 480 generations.

| Check | Original step 125 | Midpoint | After 5,000 |
|---|---:|---:|---:|
| Earlier Urdu passes / 36 | 3 | 7 | 7 |
| Earlier English passes / 36 | 18 | 14 | 15 |
| Urdu validation perplexity | 4.51 | 5.05 | 4.90 |
| English validation perplexity | 6.95 | 7.53 | 7.38 |

These validation scores use 96 examples per language. On the original benchmark, chrF++ rose from 14.33 to 15.26 into Urdu and from 21.13 to 23.03 into English. Summary ROUGE-L rose from 0.1740 to 0.1838 in Urdu and fell from 0.2651 to 0.2388 in English.

## Translation diagnostic

Only 584 Tatoeba examples trained English → Urdu. Of 941 distinct lowercased English word forms in those prompts, 556 occurred once. Each of the eight fresh English sentences contained at least one form absent from those 584 examples. This counts runs of letters a–z, without stemming, and says nothing about the tokenizer's vocabulary or pretraining exposure.

We sampled 64 training examples with seed 920417 and also repeated the eight fresh questions using the training instruction. No output hit the 160-token cap.

| Final export | Normalized exact match | At least one shared word | chrF++ |
|---|---:|---:|---:|
| Training examples | 0/64 | 45/64 | 17.42 |
| Rephrased fresh prompts | 0/8 | 6/8 | 14.20 |

A valid paraphrase may miss exact match. A shared word can occur in an incorrect answer. The **0/8** in the fresh test came from reviewing meaning, tense and negation on the original wording. The diagnostic measures textual overlap only. A useful next experiment would vary translation coverage while keeping the English share, training budget, export precision and evaluation procedure fixed.

## Evaluation and replay

Both question sets used greedy ChatML generation on MPS in FP16, batches of eight, repetition penalty 1.1 and up to 160 new tokens. The original benchmark allowed 512. Raw checkpoints and BF16-rounded exports can give different answers after loading into FP16. This affects comparisons across tables and the raw baseline versus final export.

Three model reviewers split each set, saw shuffled anonymous responses and applied a frozen rubric. Close decisions received a second review before identities were revealed. Empty or unfinished responses failed. Identical answers shared a decision. Passing required a correct answer in the requested language and format without material errors. These model reviews used no paid judge calls and remain separate from the pending human worksheet.

From the project root with the original local artifacts present, run

```bash
shasum -a 256 -c docs/experiment/followup.sha256
.venv/bin/python -m eval.followup --work work
HF_HUB_OFFLINE=1 .venv/bin/python -m eval.translation_probe --root work/urdu5000
```

The first command checks the [artifact manifest](experiment/followup.sha256). The second recounts saved decisions for checkpoint selection, the repeated set and the fresh test without loading models. Missing task counts in its output mean zero passes. The third runs 72 local generations on the final export. The private inputs, blinded mappings, attribution records, historical launchers and weights remain in the experiment workspace. A fresh clone can run the fixture tests with `.venv/bin/python -m pytest -q tests/test_followup.py` after setup. It cannot reconstruct the experiments from hashes alone.
