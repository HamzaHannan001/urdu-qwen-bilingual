---
title: Urdu English Qwen Chat
emoji: 💬
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# Bilingual Urdu–English chat demo

For the [evaluated step 125 candidate](../docs/CHECKPOINT_125.md), run this from the checkout with the original training artifacts present.

```bash
python3.12 run.py demo --model work/sft10517/runs/sft-on-cpt/checkpoint-125
```

Open [the local demo](http://127.0.0.1:7860). To access the work Mac from a laptop, run `ssh -N -L 7860:127.0.0.1:7860 YOUR_WORK_MAC` on the laptop, using your usual SSH destination. Keep the tunnel open. The page title identifies checkpoint 125. Its Urdu factual answers can be wrong even when fluent. The chat passes the last eight messages from the current conversation. The model can still repeat a question or lose track of earlier details.

## Three-model demo

The [comparison](../docs/BILINGUAL_BALANCE.md) opens **Bilingual Assistant · Checkpoint 150** first. Steps 150 and 225 come from the separate 6,000-example training run. Step 125 is the original reference. All three models can give incorrect or empty answers.

With read access to the [private Hugging Face repositories](../README.md#hugging-face-hub-model-weights-deliverable), run these commands from the checkout after setup. Skip login if the project already uses an authorized account.

```bash
python3.12 run.py hf-login
python3.12 run.py demo \
  --model junaidalam1177/qwen2.5-0.5b-urdu-bilingual-150 --primary-label "Bilingual Assistant · Checkpoint 150" \
  --compare-model junaidalam1177/qwen2.5-0.5b-urdu-conversation-225 --compare-label "Conversational Assistant · Checkpoint 225" \
  --compare-model junaidalam1177/qwen2.5-0.5b-urdu-chat-125 --compare-label "Original Assistant · Checkpoint 125"
```

To use the original local checkpoints instead, run the following command.

```bash
python3.12 run.py demo \
  --model work/balance6000/runs/balance6000/checkpoint-150 --primary-label "Bilingual Assistant · Checkpoint 150" \
  --compare-model work/balance6000/runs/balance6000/checkpoint-225 --compare-label "Conversational Assistant · Checkpoint 225" \
  --compare-model work/sft10517/runs/sft-on-cpt/checkpoint-125 --compare-label "Original Assistant · Checkpoint 125"
```

Each tab has its own chat and controls. Models stay loaded and share one generation lock. Refreshing clears chats. Repeat `--compare-model` in tab order, with one `--compare-label` per additional model or no labels for automatic titles.

## Compare two models

To try the [conversation pilot](../docs/CONVERSATION_PILOT.md) alongside checkpoint 125, run one server with both sets of local weights.

```bash
python3.12 run.py demo --model work/sft10517/runs/sft-on-cpt/checkpoint-125 \
  --compare-model work/chat1500/runs/chat1500/final --compare-label "Conversation pilot · 1,500 examples"
```

Checkpoint 125 opens first. Each tab keeps its own messages and generation settings within the current browser session. Enter the same introduction and follow-up in each tab at temperature zero for a repeatable comparison. Refreshing clears both chats. Both models stay loaded and take turns using the GPU. The pilot improved short recall but lost some English factual answers.

The optional `--compare-model` flag accepts a model folder or Hub ID. Use `--compare-label` to name the second tab. Omit both flags to load only the first model.

## Copy a conversation

With the locked Gradio version, **Copy conversation** in the top-right toolbar copies the active tab's transcript with user and assistant labels. Copying runs in the browser. If automatic copying is blocked, use the selected text in the dialog and press Cmd+C or Ctrl+C. Copy before refreshing to keep your messages.

## Other checkpoints

From the repository root, use `python3.12 run.py demo` for a standard run. For the completed Mac experiment with the local exports present, use

```bash
python3.12 run.py demo --root work/sft6400 --budget balanced
```

This loads the CPT → SFT export. Use `--model work/sft6400/runs/sft-on-base/final` for the direct SFT control. Gradio defaults to loopback. Leave `--share` off unless you intend to create a public link.

Both models may repeat themselves, invent facts or mistranslate text. On the 60-prompt evaluation, the CPT → SFT model reached the generation limit on 26 of 30 Urdu answers. Verify answers independently. The matched research exports remain local.

The later [Urdu experiments](../docs/URDU_FOLLOWUP.md) are separate. For a local comparison with the additional 5,000-example export, use `python3.12 run.py demo --root work/sft6400 --budget balanced --model work/urdu5000/runs/urdu5000/final` with the saved weights present. This model answered more Urdu reading and arithmetic questions but fewer English questions on the fresh test.

Deploy as a Space:
1. Create a Gradio Space and upload `demo/app.py`, `demo/requirements.txt`, this `README.md`
   and `data_prep/normalize.py` (placed next to `app.py` as `normalize.py`).
2. Set `GRADIO_SERVER_NAME=0.0.0.0` for the hosted container. In the Space settings add the variable `MODEL_ID=<user>/qwen2.5-0.5b-urdu-chat` (the model must be
   public, or add an `HF_TOKEN` secret for a private one).
