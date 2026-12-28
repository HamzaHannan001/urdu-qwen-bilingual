# Replaying the Mac experiments

Use the [setup instructions](../README.md#start-here-new-to-the-project), the Mac lockfile and a new output directory. The commands below train real models. To inspect runner commands without starting work, append `--dry-run` to each `run.py` invocation. Stop if any stage fails. Never reuse the original `work/balanced`, `work/sft6400`, `work/sft10517` or `work/formal125` directories for a new experiment.

## Matched comparison

From the checkout with verified Assignment 1 files in `work/train_data` and FLORES+ access, run

```bash
source .venv/bin/activate
export HF_HOME="$PWD/work/hf_cache"
ROOT="$PWD/work/replay"
python run.py stage1 --a1 work/train_data --root "$ROOT" --budget balanced
python run.py stage2 --root "$ROOT" --budget balanced --replay-mac
python run.py stage3 --root "$ROOT" --budget balanced --replay-mac
```

The balanced budget selects 15M main CPT tokens and 2.5M per ratio. The replay flag uses PyTorch FP32 AdamW, batch one and the original logging and save intervals. The [matched recipe](../configs/sft_matched.yaml) draws 10,517 conversations with seed 42. It groups by length, uses 64 examples per update and enables non-reentrant activation checkpointing at update 76. Both arms evaluate, save and finish after update 100 of the 165-update schedule. Reducing the shuffled pool to 6,400 changes order. Setting `max_steps=100` changes learning rates.

Inspect each run's `training_window.json` and `trainer_state.json` before proceeding. The recorded counts should be 6,400 examples and 100 completed updates. This recipe recreates the schedule from scratch. The historical CPT arm resumed after a memory failure from step 75. A new run can differ numerically. Compare the [original revisions and checksums](RESULTS.md#reproduction-and-artifact-access) before interpreting scores.

For the original matched evaluation, preview `python run.py stage4 --root "$ROOT" --budget balanced --dry-run`. Removing the preview flag starts evaluation and can incur judge charges. Keep the shared spending ledger across experiments.

## Original step 125

Use a separate runs directory to replay the CPT arm through all 165 updates and keep the five most recent checkpoints. This requires roughly 30 GB for optimizer checkpoints alone. The final partial batch contains 21 examples.

```bash
RUNS="$ROOT/continuation"
python -m train.sft --config configs/sft_matched.yaml --data-root "$ROOT/data" --runs-root "$RUNS" \
  --set "model_name_or_path=$ROOT/runs/cpt-u75-15M/final" stop_after_updates=null \
  save_total_limit=5 delete_checkpoints=false
MODEL="$RUNS/sft-on-cpt/checkpoint-125"
python run.py demo --model "$MODEL"
```

For the recorded experiment the corresponding model is `work/sft10517/runs/sft-on-cpt/checkpoint-125`. Keep its raw weights separate from the BF16 export at step 165. The later Urdu mix uses [a separate recipe](../configs/sft_urdu_followup.yaml). With the original restricted split available, the equivalent command is

```bash
python -m train.sft --config configs/sft_urdu_followup.yaml --data-root work/urdu5000/data \
  --runs-root "$ROOT/urdu-followup" --set "model_name_or_path=$MODEL"
```

That run starts a fresh optimizer and shuffles without length grouping. Its source filters, language counts and caveats are in the [follow-up report](URDU_FOLLOWUP.md). Recreating the private examples, reviewer decisions or original machine state from a clean clone is outside these recipes.

## Candidate vs base and Instruct

Use the same shell variables above. Check that the [frozen prompt digest](experiment/step125.sha256) matches before comparing with the original numbers. The commands below generate fresh answers and compute perplexity, without calling a judge.

```bash
R="$ROOT/step125-results"
cmp "$ROOT/eval/prompts.jsonl" eval/prompts.jsonl
python -m eval.generate --model "step125=$MODEL" --model instruct=Qwen/Qwen2.5-0.5B-Instruct \
  --batch-size 8 --max-new-tokens 512 --out "$R/generations"
python -m eval.generate --model base=Qwen/Qwen2.5-0.5B --mode fewshot \
  --batch-size 8 --max-new-tokens 512 --out "$R/generations"
python -m eval.auto_metrics --gens "$R/generations" --out "$R/auto_metrics.json"
python -m eval.perplexity --model "step125=$MODEL" --model base=Qwen/Qwen2.5-0.5B \
  --model instruct=Qwen/Qwen2.5-0.5B-Instruct --out "$R/ppl" --max-tokens 200000 \
  --dataset "ur=$ROOT/data/urdu/test.jsonl.gz" --dataset "en_fineweb=$ROOT/data/english/heldout.jsonl.gz" \
  --dataset en_wikitext=hf:wikitext --wikitext-revision b08601e04326c79dfdd32d625aee71d232d685c3
```

**Paid evaluation.** The next two commands send the prompts and answers to the configured judge. A fresh run requests 180 individual ratings and 240 comparisons. The [recorded run](CHECKPOINT_125.md) reused 120 verified baseline ratings. Exit 75 means the batch is pending. Repeat the same command with unchanged inputs to collect it. Wait for both to succeed before aggregating.

```bash
python -m eval.judge pointwise --models step125 instruct base --gens "$R/generations" --out "$R/judge" \
  --backend openai --batch --judge-model gpt-6.2-sol --effort medium
python -m eval.judge pairwise --pair step125:base --pair step125:instruct --gens "$R/generations" \
  --out "$R/judge" --backend openai --batch --judge-model gpt-6.2-sol --effort medium
python -m eval.aggregate --results "$R" --models step125 instruct base
```

The candidate report omits RQ2 because these three models exclude the matched direct SFT control.

## Conversation pilot

The [48 synthetic conversations](../eval/dialogue_prompts.jsonl) contain six scenarios in each language with four variations per scenario. They can be replayed with a local chat checkpoint. The separate user-reported example stays private. Use the original `MODEL` and `ROOT` variables above. To repeat only the baseline, omit the second model argument.

The [pilot recipe](../configs/sft_chat_followup.yaml) requires the separate 1,500 training examples and 192 validation examples. The repository does not include this private split. With those inputs available locally, start a new run from the original raw step 125 weights. The optimizer and scheduler start fresh.

```bash
python -m train.sft --config configs/sft_chat_followup.yaml --data-root work/chat1500/data \
  --runs-root "$ROOT/conversation" --set "model_name_or_path=$MODEL"
python -m eval.generate --mode dialogue --prompts eval/dialogue_prompts.jsonl \
  --model "step125=$MODEL" --model "pilot=$ROOT/conversation/chat1500/final" \
  --batch-size 8 --max-new-tokens 64 --repetition-penalty 1.1 --out "$ROOT/dialogue"
```

Each model generates its own earlier replies. The output includes the message history, with the last answer and its token count and cutoff flag at the top level. Read the [scoring rules and limitations](CONVERSATION_PILOT.md) before comparing answers. Generation alone does not reproduce the blinded review or the separate general question sets.

## Bilingual balance

The [6,000-example comparison](BILINGUAL_BALANCE.md) used a separate local split and the original 75% Urdu CPT weights. With the recorded artifacts present, verify them from the checkout with `shasum -a 256 -c docs/experiment/balance6000.sha256`. The checksum for the local questions includes the six unscored cases excluded from the public prompt file.

To repeat training with those inputs, activate the project environment and choose a fresh output directory. This starts a new optimizer and trains all 300 updates.

```bash
OUT=$(mktemp -d work/balance-replay.XXXXXXXX)
python -m train.sft --config configs/sft_on_cpt.yaml --profile work/sft6400/hw_profile.json \
  --data-root work/balance6000/data --runs-root "$OUT" --set run_name=balance6000 \
  model_name_or_path="$PWD/work/balanced/runs/cpt-u75-15M/final" max_length=768 \
  max_train_examples=null per_device_batch_size=1 gradient_checkpointing=true \
  examples_per_step=20 num_train_epochs=1 assistant_logits_only=true learning_rate=1.5e-5 \
  warmup_ratio=0.06 logging_steps=1 save_steps=75 eval_steps=75 eval_max_examples=96 \
  report_to=none seed=42 sample_max_new_tokens=96 group_by_length=false save_dtype=float32 \
  delete_checkpoints=false save_total_limit=4 push_to_hub=false
```

Use the [three-tab launch command](../demo/README.md#three-model-demo) with the appropriate output paths. Keep these checkpoints separate from the matched RQ2 exports.
