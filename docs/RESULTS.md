# Bilingual Qwen results · 28 December 2026

**Continued pre-training (CPT) improved Urdu text prediction. Its effect on answer quality remains uncertain.** After supervised fine-tuning (SFT), the CPT model had 25.2% lower Urdu test perplexity than direct SFT. The 60-prompt comparison gave a small score advantage to CPT, but the confidence interval includes zero. Both chat models often repeated themselves in Urdu.

[Experiment log](TRACKER.md) · [Research plan](PROJECT_PLAN.md) · [Artifact checksums](experiment/checksums.sha256)

## RQ1 — How much Urdu should the model see?

Each comparison used 2,499,584 tokens from the same sampling order. Lower perplexity (PPL) means better prediction of the held-out text. The base row provides a reference before training.

| Urdu share | model | Urdu PPL (ur) | English PPL (en_fineweb) |
|---|---|---|---|
| – (no CPT) | base | 11.46 | 13.48 |
| 50% | abl-u50 | 9.14 | 13.52 |
| 75% | abl-u75 | 8.70 | 13.55 |
| 90% | abl-u90 | 8.64 | 13.64 |
| 100% | abl-u100 | 8.61 | 13.81 |

We retained **75% Urdu and 25% English**. Moving from 50% to 75% reduced Urdu PPL by 0.44 while English PPL rose by 0.03. Moving from 75% to 100% gained only another 0.09 in Urdu and cost 0.26 in English. The separate main run used 14,999,552 tokens at 75% Urdu. Its larger budget rules it out of this equal-token comparison.

![Urdu and English perplexity at four Urdu shares](experiment/rq1_tradeoff.png)

## RQ2 — Does CPT improve the chat model?

Both arms trained on the same 6,400 conversations, in the same order, with the same learning rates. The judge scored CPT → SFT **5.20/10** and direct SFT **4.96/10**. The paired difference from unrounded scores was +0.233 (95% bootstrap CI −0.033 to +0.521, paired bootstrap p = 0.094, Wilcoxon p = 0.155). The mean difference was +0.10 on Urdu responses and +0.37 on English responses.

We also asked the judge to compare answers without model identities, reversing their order for each prompt. A win counts as one and a tie as half. The rate averages both orders, including order-dependent decisions. CPT → SFT earned 44.2% against direct SFT. Neither comparison establishes a clear winner.

| comparison | prompts | incomplete | win rate of first (tie = 0.5) | consistent wins | consistent losses | consistent ties | order-dependent |
|---|---|---|---|---|---|---|---|
| sft-on-cpt vs instruct | 60 | 0 | 0.41 [0.30, 0.53] | 21 | 31 | 4 | 4 |
| sft-on-cpt vs sft-on-base | 60 | 0 | 0.44 [0.33, 0.55] | 18 | 26 | 9 | 7 |

### Test perplexity and bits per byte

Each cell shows PPL / bits per UTF-8 byte. Lower is better for both measures. All nine models scored the same 191,507 Urdu tokens (37 documents), 199,368 FineWeb-Edu tokens (246 documents) and 184,924 WikiText-103 tokens (37 articles). The 200k-token cap takes a prefix of whole documents. Context was 1,024 tokens with a stride of 512.

| model | en_fineweb | en_wikitext | ur |
|---|---|---|---|
| sft-on-cpt | 14.22 / 0.813 | 13.00 / 0.868 | 6.70 / 1.010 |
| sft-on-base | 14.17 / 0.812 | 12.76 / 0.861 | 8.95 / 1.164 |
| instruct | 14.07 / 0.810 | 13.14 / 0.871 | 12.05 / 1.322 |
| base | 13.48 / 0.797 | 11.98 / 0.840 | 11.46 / 1.295 |
| cpt | 13.58 / 0.799 | 12.24 / 0.847 | 6.29 / 0.977 |
| abl-u100 | 13.81 / 0.804 | 12.43 / 0.853 | 8.61 / 1.144 |
| abl-u50 | 13.52 / 0.798 | 12.16 / 0.845 | 9.14 / 1.175 |
| abl-u75 | 13.55 / 0.799 | 12.22 / 0.847 | 8.70 / 1.149 |
| abl-u90 | 13.64 / 0.801 | 12.29 / 0.849 | 8.64 / 1.145 |

### Answer quality

Five models answered 60 prompts each, ten per task and target language. We used greedy decoding, batch size 8, a repetition penalty of 1.1 and a 512-token cap. Base and CPT used few-shot prompts. The three chat models used the bilingual chat template.

GPT-6.2 Sol scored each response on four criteria from 1 to 10 with equal weight. Brackets show 95% bootstrap intervals. The two Batch jobs completed 300 individual ratings and 240 comparisons at medium effort with a 2,048-token output cap. Recorded usage cost USD 0.5905 for these jobs and USD 0.619307 including earlier checks.

| model | n | overall | QA (en) | QA (ur) | Summ. (en) | Summ. (ur) | Ur→En | En→Ur |
|---|---|---|---|---|---|---|---|---|
| sft-on-cpt | 60 | 5.20 [4.72, 5.67] | 7.75 [6.83, 8.68] | 3.42 [3.33, 3.52] | 6.72 [6.38, 7.15] | 5.00 [4.62, 5.33] | 5.58 [5.47, 5.67] | 2.70 [2.02, 3.27] |
| sft-on-base | 60 | 4.96 [4.44, 5.49] | 7.88 [7.12, 8.65] | 3.27 [3.20, 3.35] | 6.58 [6.12, 7.17] | 5.03 [4.50, 5.53] | 4.50 [3.30, 5.38] | 2.52 [2.00, 3.00] |
| instruct | 60 | 5.32 [4.68, 5.93] | 8.85 [8.12, 9.47] | 3.58 [3.10, 4.10] | 7.47 [6.90, 8.12] | 4.42 [2.90, 5.78] | 5.40 [5.28, 5.53] | 2.17 [1.60, 2.80] |
| base | 60 | 4.92 [4.25, 5.57] | 8.78 [8.12, 9.40] | 4.22 [3.38, 5.00] | 6.38 [5.78, 7.05] | 2.52 [1.43, 3.95] | 5.42 [5.22, 5.62] | 2.17 [1.68, 2.77] |
| cpt | 60 | 4.73 [4.23, 5.26] | 7.62 [6.90, 8.35] | 3.60 [3.50, 3.75] | 6.15 [5.58, 6.80] | 4.38 [3.77, 5.00] | 4.88 [4.38, 5.25] | 1.77 [1.23, 2.40] |

![Task scores for both SFT arms, Instruct and the base model, with 95% intervals](experiment/judge_scores.png)

| model | correctness | fluency | instruction_following | language_consistency |
|---|---|---|---|---|
| sft-on-cpt | 2.57 | 5.80 | 2.85 | 9.57 |
| sft-on-base | 2.62 | 5.28 | 2.82 | 9.13 |
| instruct | 2.98 | 6.03 | 3.77 | 8.48 |
| base | 3.00 | 5.83 | 3.07 | 7.77 |
| cpt | 2.47 | 5.08 | 2.62 | 8.77 |

### Automatic metrics

Language match, Roman Urdu, repetition and cutoff columns are fractions of all 60 answers per model. Higher chrF++ and ROUGE-L indicate greater overlap with reference translations and summaries respectively.

| model | language match | Roman Urdu | repetition | cut off | chrF++ Ur→En | chrF++ En→Ur | ROUGE-L ur | ROUGE-L en |
|---|---|---|---|---|---|---|---|---|
| sft-on-cpt | 0.95 | 0.03 | 0.33 | 0.43 | 20.88 | 7.22 | 0.119 | 0.222 |
| sft-on-base | 0.92 | 0.02 | 0.30 | 0.43 | 16.65 | 10.39 | 0.129 | 0.238 |
| instruct | 0.93 | 0.05 | 0.10 | 0.13 | 24.07 | 10.67 | 0.075 | 0.165 |
| base | 0.80 | 0.20 | 0.10 | 0.12 | 21.6 | 4.19 | 0.055 | 0.105 |
| cpt | 0.87 | 0.12 | 0.23 | 0.22 | 22.06 | 1.87 | 0.129 | 0.150 |

## Independent Evaluation

GPT-6.3 Astra (High) scored 15 sampled answers using the same rubric, with the model identities, original ratings and reasons hidden. We froze its scores before revealing Sol's judgments. The sample covered nine Urdu and six English responses across six questions, six translations and three summaries.

Astra agreed with **14 of 15 decisions (93.3%)**, partly agreed with one and rejected none. Full agreement means the main judgment and scores were reasonable, allowing minor scoring differences. For `sum-ur-09`, both reviewers noted a missing detail, repetition and truncation. Astra gave more credit for correctly reporting the transfer to an ordinary court.

| Criterion | Exact score matches | Within one point |
|---|---:|---:|
| Correctness | 10/15 | 14/15 |
| Fluency | 13/15 | 15/15 |
| Instruction following | 10/15 | 12/15 |
| Language consistency | 13/15 | 14/15 |
| Total | 46/60 | 55/60 |

This small sample measures agreement between two models from the same family. Both can make the same mistake. The agreement rate cannot establish answer accuracy. The planned human spot check remains open.

## Failure analysis

On 30 Urdu-target prompts, CPT → SFT averaged **9.13/10 for language consistency** and **2.10/10 for correctness**. Of 26 answers cut off, 18 also triggered the repetition detector. One further answer looped without hitting the limit. The ten selected cases below illustrate what went wrong. Prompt IDs refer to the local frozen set.

| Model | Prompt ID | Observed failure | Why it matters |
| --- | --- | --- | --- |
| CPT → SFT | qa-ur-01 | The answer invents a book title and repeats it to the token limit. | The question asks for Pakistan’s national poet and one book. The answer gives neither Iqbal nor a correct title despite using Urdu throughout. |
| CPT → SFT | qa-ur-02 | The answer changes prices and discount percentages mid-calculation. | A 20% discount on 500 rupees removes 100 rupees. The model never gives the 400-rupee final price. |
| CPT → SFT | sum-ur-02 | The response copies several details from the article and reaches 512 tokens. | It misses the two-to-three-sentence instruction and obscures who issued the directive. Relevant words alone can boost text overlap. |
| CPT → SFT | tr-en2ur-05 | An Urdu fragment gives way to English prose that places the island in New Jersey. | The answer changes language, adds a location absent from the source and omits the caldera description. |
| CPT → SFT | tr-ur2en-01 | The English answer drops survivors and relatives, narrows the victims to women and supplies an unsupported motive. | This fluent sentence earned 5.75/10 overall despite a correctness score of 1. The average gives equal weight to fluency and language consistency. |
| Direct SFT | qa-ur-07 | A weekday calculation turns into a repeated claim about a film in 1980. | Ten days after Monday is Thursday. This example shows that repetition also occurs without CPT. |
| Direct SFT | tr-ur2en-04 | The reply repeatedly paraphrases the source in Urdu. | The request specifies English. Source copying can preserve terminology while failing the language instruction. |
| Instruct | sum-ur-03 | The response opens in English and invents a narrative about crime and deportation. | It misses both the requested Urdu summary and the topic of a potential Indian coalition government. |
| CPT vs base | qa-en-04 | Both name Jane Austen. Base gives the publication year. CPT describes when the novel was written and appends an irrelevant instruction to an AI assistant. | Scores fell from 9.25 to 6.50 on this item. This is a specific English regression. It cannot establish general forgetting. |
| CPT → SFT vs direct SFT | qa-en-07 | Both list renewable sources. The CPT-based response repeats itself and goes beyond the requested one advantage per source. | It scored 7.50 versus 9.00 for direct SFT. The difference concerns concision and compliance even when the main facts are present. |

The narrow Arabic letter-variant check flagged no responses. It does not measure broader spelling quality. The English example illustrates an individual regression. The full test results above provide the English retention comparison.

## Candidate benchmark

The original continuation checkpoint 125 scored **5.81/10** on the same 60 prompts. Its head-to-head scores were 57.9% against Instruct and 53.3% against base. Both preference intervals include 50%. Its Urdu correctness score was only 1.93/10. See the [formal evaluation](CHECKPOINT_125.md) and [replay procedure](REPLAY.md). These results do not replace the matched RQ2 comparison.

## Follow-up Urdu pilot

After Stage 4 we fine-tuned a copy of CPT → SFT checkpoint 75 on a different mix of 1,347 Urdu and 429 English conversations. The one-pass pilot used a fresh optimizer, shuffled examples, synthetic and original data, and 111 updates. It stays outside RQ2.

We froze 48 new questions before assembling this mix. Three blinded model reviewers assessed separate groups of 16 items. A second review resolved borderline cases before revealing identities. These are strict pass counts on targeted diagnostics with a 160-token limit.

| Check | Original final | Checkpoint 75 | Pilot |
|---|---:|---:|---:|
| Urdu answers passing review | 0/40 | 0/40 | 5/40 |
| Urdu cutoffs | 37/40 | 4/40 | 2/40 |
| English answers passing review | 4/8 | 3/8 | 5/8 |

The pilot passed three reading questions, one calculation and one selection task. It missed all eight factual questions and all translation and summary tasks. On the original prompts, Urdu-to-English chrF++ fell from 21.76 at step 75 to 17.67. We kept the original exports. The small sample and multiple simultaneous changes prevent attributing the difference to any one change.

## Completing SFT and testing a new Urdu mix

Finishing the CPT arm's 10,517-conversation schedule reduced cutoffs from 26 to 10 on the original 30 Urdu prompts. Of five raw checkpoints, step 125 passed 21/72 new questions, two more than step 75. Both passed just 3/36 in Urdu.

On a second, fresh test, another 5,000 conversations improved reading and arithmetic. Urdu passes rose from 3/48 to 8/48 while English passes fell from 12/24 to 9/24. Both models missed all eight English-to-Urdu translations. We retained the original step 125 as an experimental reference and kept the matched RQ2 exports unchanged.

A separate [conversation pilot](CONVERSATION_PILOT.md) improved short recall in both languages. English general passes stayed level, but factual accuracy fell and English validation loss increased. The original checkpoint remains the demo reference.

See the [checkpoint table, data sources, translation probe and replay commands](URDU_FOLLOWUP.md). These blinded model reviews are separate from Stage 4 judging and the pending human worksheet.

## Bilingual checkpoint comparison

A [separate 6,000-example run](BILINGUAL_BALANCE.md) started from CPT. The [demo](../demo/README.md#three-model-demo) opens on step 150, which passed five more English questions and one fewer Urdu question than original step 125 on the confirmation set. Step 225 led the earlier Urdu dialogue check. These results use a different rubric and different prompts from Stage 4.

## Reproduction and artifact access

- The experiment used the Mac lockfile, PyTorch MPS, training seed 42, mixture seed 1234, SFT data seed 417 and prompt seed 2026. The checkout was `7b5db04` with the assistant-only projection change included in this branch. [Stage 3](../README.md#stage-3-supervised-fine-tuning-implemented) explains the recovery schedule and its limitations.
- Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, Instruct revision `7ae557604adf67be50417f59c2c2f167def9a775`, WikiText revision `b08601e04326c79dfdd32d625aee71d232d685c3`. These were the cached revisions at evaluation.
- Stage 1 builds the prompt set from [handwritten questions](../eval/qa_prompts.jsonl), XL-Sum and gated FLORES+. The raw Stage 4 prompts, generated answers, judge worksheets and matched weights stay in the experiment workspace. The [private Hugging Face release](../README.md#hugging-face-hub-model-weights-deliverable) contains only the three later demo checkpoints.
- With the original files present, run `shasum -a 256 -c docs/experiment/checksums.sha256` from the checkout. The manifest identifies exact artifacts. Retraining or resampling a model judge can produce different bytes. The recovery root `work/sft6400` references the original `work/balanced` data and CPT exports.
- To regenerate the main tables offline, copy the saved results directory to a fresh path and run `.venv/bin/python -m eval.aggregate --results PATH_TO_COPY --models sft-on-cpt sft-on-base instruct base cpt --rq1-models abl-u50 abl-u75 abl-u90 abl-u100`. The independent review and follow-up pilot are separate analyses.
