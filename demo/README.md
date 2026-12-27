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

Local: `python run.py demo`, or `python demo/app.py --model work/runs/sft-on-cpt/final` (`--share` gives a temporary public link).

Deploy as a Space:
1. Create a Gradio Space and upload `demo/app.py`, `demo/requirements.txt`, this `README.md`
   and `data_prep/normalize.py` (placed next to `app.py` as `normalize.py`).
2. In the Space settings add the variable `MODEL_ID=<user>/qwen2.5-0.5b-urdu-chat` (the model must be
   public, or add an `HF_TOKEN` secret for a private one).
