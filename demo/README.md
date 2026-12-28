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

From the repository root, use `python3.12 run.py demo` for a standard run. For the completed Mac experiment with the local exports present, use

```bash
python3.12 run.py demo --root work/sft6400 --budget balanced
```

This loads the CPT → SFT export. Use `--model work/sft6400/runs/sft-on-base/final` for the direct SFT control. Gradio binds to all network interfaces. Use a trusted network and leave `--share` off unless you intend to create a public link.

Both models may repeat themselves, invent facts or mistranslate text. On the 60-prompt evaluation, the CPT → SFT model reached the generation limit on 26 of 30 Urdu answers. Verify answers independently. Hub publication is pending.

The later [Urdu experiments](../docs/URDU_FOLLOWUP.md) are separate. For a local comparison with the additional 5,000-example export, use `python3.12 run.py demo --root work/sft6400 --budget balanced --model work/urdu5000/runs/urdu5000/final` with the saved weights present. This model answered more Urdu reading and arithmetic questions but fewer English questions on the fresh test.

Deploy as a Space:
1. Create a Gradio Space and upload `demo/app.py`, `demo/requirements.txt`, this `README.md`
   and `data_prep/normalize.py` (placed next to `app.py` as `normalize.py`).
2. In the Space settings add the variable `MODEL_ID=<user>/qwen2.5-0.5b-urdu-chat` (the model must be
   public, or add an `HF_TOKEN` secret for a private one).
