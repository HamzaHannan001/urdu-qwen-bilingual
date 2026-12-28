# Can the assistant use an earlier turn?

**Keep [checkpoint 125](CHECKPOINT_125.md) as the reference.** Extra training helped short conversations in both languages, but the pilot missed the English retention requirement. It lost four of the nine English factual answers that the original got right. This experiment leaves the matched Stage 3 comparison, formal Stage 4 scores and live demo unchanged.

## Paired results

| Check | Checkpoint 125 | Pilot | Gained | Lost |
|---|---:|---:|---:|---:|
| Urdu conversation | 3/24 | 13/24 | 11 | 1 |
| English conversation | 7/24 | 24/24 | 17 | 0 |
| Urdu general questions | 3/48 | 5/48 | 3 | 1 |
| English general questions, follow-up set | 11/24 | 11/24 | 2 | 2 |
| English general questions, selection set | 17/36 | 17/36 | 4 | 4 |

English stayed at 28/60 on the two general sets. The pilot gained six answers and lost six. Factual answers fell from 9/10 to 5/10. For example, it correctly named oxygen, then added an inaccurate claim about human body composition. Better summaries offset some of the losses. Neither model passed any of the eight translation questions into Urdu on the follow-up set.

| Conversation scenario, four variations each | Urdu before | Urdu after | English before | English after |
|---|---:|---:|---:|---:|
| User's name | 2 | 4 | 0 | 4 |
| Home city | 0 | 2 | 0 | 4 |
| Purchased item | 0 | 0 | 3 | 4 |
| Number on a slip | 0 | 4 | 4 | 4 |
| Pet's name | 0 | 3 | 0 | 4 |
| Changed destination | 1 | 0 | 0 | 4 |

The pilot could repeat a name or number but often ignored a correction in Urdu. In one exchange the user switched destinations from Murree to Khanewal. The model still chose Murree. These six scenarios reuse question patterns. Near variants of the name question occurred in training. The scores measure short, in-session recall and give limited evidence about unscripted conversations or longer histories.

## Training and evaluation

We froze the [48 synthetic conversations](../eval/dialogue_prompts.jsonl) and decision criteria before assembling training data. The pilot started from the original raw step 125 of 165, with fresh optimizer state. On 28 December 2026 the M1 Max completed all 75 updates in one pass. The trainer reported 376 seconds for 306,602 input tokens including 70,614 supervised tokens. The effective batch was 20, with cosine decay from a peak of 0.000005. See the [recipe and replay commands](REPLAY.md#conversation-pilot).

The 1,500 conversations had unique normalized openings. The Urdu portion used 600 multi-turn dialogues, 300 everyday questions including arithmetic, and 200 instructions. The English portion used 80 dialogues and 320 examples from the existing training split. These came from No Robots (130), Alpaca Cleaned (65), Dolly (60), Bactrian (40) and XL-Sum (25). The new material used agent-authored templates and examples. We screened for protected passages, held-out user turns and duplicate openings. The dialogue training rows excluded the test answer values.

Each model saw the same user turns and generated its own earlier replies. We used greedy decoding, repetition penalty 1.1 and a 64-token limit per conversation reply. The separate user-reported example was excluded. Replaying the 48 public conversations on both models reproduced all 96 final answers. One earlier baseline reply varied when the extra example was omitted from batching.

Three independent model reviewers split the dialogue, Urdu and English sets. They saw shuffled, anonymous options with identical answers grouped together. A pass required the requested fact or task in the right language and format without an invented or contradictory claim. Minor grammar errors were allowed. Empty, unfinished and echoed answers failed. We scored the last reply in each conversation. A correct final answer can follow a poor opening. See [paired decisions](experiment/conversation_checks.csv).

The general panels reuse the [earlier diagnostic sets](URDU_FOLLOWUP.md) with a 160-token limit. We verified the saved checkpoint 125 outputs and rescored both sides together. Two baseline answers received stricter decisions this time, one about a ticket and one about a well. This explains the one-point differences from the earlier English counts of 12/24 and 18/36. The original results remain unchanged.

## Decision

Before training we required improved Urdu conversation scores, no decline on the other panels and no increase in English validation loss. On the same 96 validation examples per language, English loss rose from 1.9392 to 1.9453. English perplexity rose from 6.953 to 6.996 and Urdu perplexity rose from 4.511 to 5.152. Lower values are better. The small English loss change alone cannot establish a broad regression, but it fails the preset rule. The pilot stays experimental.

The [artifact manifest](experiment/chat1500.sha256) identifies the local inputs and outputs. No paid judge calls or model uploads were made for this pilot.
