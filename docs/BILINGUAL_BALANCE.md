# Bilingual balance after 6,000 training examples

**Step 150 passed five more English questions and one fewer Urdu question than the original step 125 on the separate confirmation set.** The [three-model demo](../demo/README.md#three-model-demo) opens with step 150, offers step 225 for conversation and retains [original step 125](CHECKPOINT_125.md) as the research reference. Neither new checkpoint demonstrated a general Urdu improvement.

## Development and confirmation

Each set had four questions per language for each of eight tasks covering facts, arithmetic, logic, dialogue, privacy, instruction following, translation and summarization. We froze the questions and scoring protocol before assembling training data. Six additional scenarios were excluded from ranking.

| Model | Development Urdu /32 | Development English /32 | Confirmation Urdu /32 | Confirmation English /32 |
|---|---:|---:|---:|---:|
| Original 125 | 1 | 13 | 2 | 12 |
| [Conversation pilot](CONVERSATION_PILOT.md) | 3 | 11 | 2 | 13 |
| New 75 | 2 | 10 | — | — |
| **New 150** | **3** | **15** | **1** | **17** |
| New 225 | 1 | 12 | — | — |
| New 300 | 3 | 14 | — | — |

We ranked the four new checkpoints by the lower of their two development pass counts. Ties favored the higher harmonic mean of the pass rates, then the smaller language gap, then the earlier step. Steps 150 and 300 tied at three Urdu passes. One extra English pass gave 150 the lead. All three Urdu passes at 150 came from dialogue.

Only step 150 and the two controls took the confirmation test. Against original 125, step 150 gained nine English answers and lost four. It gained one Urdu answer and lost two. Its only Urdu pass was in logic. It failed all four translations in each direction. We kept the development selection fixed.

## Earlier dialogue exercise

After confirmation, we compared all four new checkpoints on the [previously used dialogues](../eval/dialogue_prompts.jsonl), reusing verified control responses. Each language had six scenarios with four close variations each. We credited correct recall on the final turn even with understandable grammatical errors.

| Model | Urdu /24 | English /24 |
|---|---:|---:|
| Original 125 | 3 | 7 |
| Conversation pilot | 13 | 24 |
| New 75 | 10 | 20 |
| New 150 | 11 | 24 |
| **New 225** | **16** | **23** |
| New 300 | 15 | 23 |

Step 225 recalled names, cities and pets in all 12 Urdu cases but missed all four changed destinations. Repeated formats limit this result to a narrow conversation check.

## Method and limits

- On 28 December 2026 at revision `bd721c4`, we started fresh supervised fine-tuning from the verified 75% Urdu CPT export (14,999,552 tokens). This exploratory run leaves the [matched RQ2 comparison](RESULTS.md#rq2--does-cpt-improve-the-chat-model) unchanged.
- The mix contained 3,000 examples per language (data seed 4176000), with 96,588 Urdu and 92,628 English supervised tokens. Most examples were synthetic. We combined templates and reviewed follow-up material with Tatoeba, UQA, XL-Sum, Urdu News, Dolly and No Robots. Checks covered duplicate openings, similar prompts, 13-word overlap with protected material and validation data, and answer masking. Related concepts and repeated templates may remain.
- PyTorch on M1 Max MPS ran one shuffled FP32 epoch with full parameter updates, seed 42, AdamW, effective batch 20, 18 warm-up steps and cosine decay from 0.000015. We saved every 75 updates through step 300.
- Greedy FP16 generation used batch size eight, repetition penalty 1.1 and a limit of 96 new tokens (64 for the earlier dialogues). Models used their own conversation history. Codex agents graded blinded answers. The main sets required complete, correct answers in the requested language without materially false additions. Small samples, subjective grading and one training seed limit the conclusions.

## Verify the counts

The [frozen questions](../eval/balance_prompts.jsonl) contain all 128 scored prompts, excluding the six unscored scenarios. In the [per-question grades](experiment/balance_passes.csv), sum each model column by split and language suffix. A blank means the model was not evaluated. The columns `ref` and `pilot` identify original 125 and the conversation pilot.

The [replay notes](REPLAY.md#bilingual-balance) cover local inputs and training. The run-specific preparation scripts, training data, private scenarios, blind grading files and original FP32 weights remain local. [Private BF16 exports](../README.md#hugging-face-hub-model-weights-deliverable) are available for steps 150 and 225 and the original step 125. A fresh checkout alone cannot reproduce the run.
