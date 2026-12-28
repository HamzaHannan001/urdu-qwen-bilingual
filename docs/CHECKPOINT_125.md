# Checkpoint 125 on the Stage 4 benchmark

**The final evaluated model finished 59 of 60 answers and received the highest average rubric score. Its factual accuracy remains weak.** The judge gave it 9.88/10 for using the requested language and 2.57/10 for correctness. On Urdu answers those scores were 9.77 and 1.93. In the discount problem, for example, the model returned the 100-rupee discount instead of the 400-rupee sale price.

This is the raw CPT → SFT checkpoint at update 125 of the original 165-update schedule, after 8,000 conversations. The [selection experiment](URDU_FOLLOWUP.md#selecting-a-checkpoint) used 72 separate questions. The later 5,000-example run also has a checkpoint numbered 125. It is a different model. The [matched RQ2 results](RESULTS.md#rq2--does-cpt-improve-the-chat-model) still use 6,400 conversations per arm.

## Results

| Model | Judge mean / 10 (95% CI) | Urdu / 10 | English / 10 | Correctness / 10 | Cutoffs / 60 |
|---|---:|---:|---:|---:|---:|
| Step 125 | **5.81 (5.34–6.30)** | 4.78 | 6.84 | 2.57 | 1 |
| Qwen2.5-0.5B-Instruct | 5.32 (4.68–5.93) | 3.39 | 7.24 | 2.98 | 8 |
| Qwen2.5-0.5B base | 4.92 (4.25–5.57) | 2.98 | 6.86 | 3.00 | 7 |

The mean gives equal weight to correctness, fluency, instruction following and language consistency. The candidate's English mean fell below Instruct. Its one cutoff was a repetitive English-to-Urdu translation. The earlier step-100 export hit the limit 26 times. Finishing an answer does not guarantee a correct answer.

![Judge scores by task and requested language with bootstrap intervals](experiment/step125_scores.png)

| Step 125 versus | Head-to-head score (95% CI) | Consistent wins | Losses | Ties | Order-dependent |
|---|---:|---:|---:|---:|---:|
| Instruct | 57.9% (47.5–68.8%) | 27 | 18 | 3 | 12 |
| Base | 53.3% (41.7–65.0%) | 26 | 24 | 3 | 7 |

Both answer orders count, with half credit for ties. Bootstrap samples keep both orders together for each prompt. Both intervals include 50%. The individual ratings favor the candidate more clearly than the direct preferences do. Using the same 60 prompts, the paired mean difference was +0.49 against Instruct (95% CI +0.06 to +0.95) and +0.89 against base (+0.45 to +1.38). These paired intervals use 5,000 resamples, seed 1 and sorted prompt IDs.

| Model | Urdu PPL ↓ | FineWeb PPL ↓ | WikiText PPL ↓ | chrF++ into Urdu / English ↑ | Summary ROUGE-L Urdu / English ↑ |
|---|---:|---:|---:|---:|---:|
| Step 125 | 6.79 | 14.24 | 12.99 | 14.33 / 21.13 | 0.174 / 0.265 |
| Instruct | 12.05 | 14.07 | 13.14 | 10.67 / 24.07 | 0.075 / 0.165 |
| Base | 11.46 | 13.48 | 11.98 | 4.19 / 21.60 | 0.055 / 0.105 |

## Method and limits

- On 28 December 2026, at repository revision `e69bd98`, we checked the saved candidate responses against the original checkpoint digests, decoding metadata and frozen prompts. The saved model name `125` became `step125` in a separate results directory. We retained every answer. All three models used greedy decoding, repetition penalty 1.1, batch size eight and a 512-token cap. Chat models used ChatML and the base used the original two demonstrations.
- The 60 prompts cover ten questions per task and requested language. We verified the cached reference, prompt, response, judge and rubric keys for the 120 original baseline ratings. GPT-6.2 Sol scored 60 new candidate responses and 240 blinded comparisons via Batch at medium effort with a 2,048-token completion cap. All 420 records passed validation. The new batches cost USD 0.278523 at the project rates. The cumulative ledger reached USD 0.897830 with no outstanding reservations.
- The three new perplexity measurements used FP16 on MPS, 1,024-token windows and stride 512. The original baseline results used matching source inputs and coverage of 191,507 Urdu, 199,368 FineWeb and 184,924 WikiText tokens. WikiText used revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
- The benchmark already informed earlier diagnostic work. This is a follow-up on the same prompts, with one model judge and a single training seed. These scores do not establish general superiority or measure the effect of CPT in isolation.

## Conversation limits

The 60 prompts test individual answers. A [separate multi-turn evaluation](CONVERSATION_PILOT.md) found that step 125 answered 3/24 Urdu and 7/24 English follow-ups correctly. Additional dialogue training improved both scores but missed the English retention requirement.

## Verify or repeat

The [manifest](experiment/step125.sha256) identifies the local artifacts. From the project root with the original files available, verify them and regenerate tables on a copy without sending any requests.

```bash
shasum -a 256 -c docs/experiment/step125.sha256
copy=$(mktemp -d work/recount.XXXXXXXX)
cp -R work/formal125/results/. "$copy/"
.venv/bin/python -m eval.aggregate --results "$copy" --models step125 instruct base
cmp "$copy/summary.json" work/formal125/results/summary.json
```

For a new experiment, follow the [Mac replay instructions](REPLAY.md). Launch the [local demo](../demo/README.md#three-model-demo) with the original checkpoint or the [public BF16 export](https://huggingface.co/junaidalam1177/qwen2.5-0.5b-urdu-chat-125). The default publication command still targets the matched exports. Never upload a raw trainer directory containing optimizer state.
