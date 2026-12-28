"""Bilingual Urdu/English chat demo (Gradio), also deployable as a Hugging Face Space.

    python demo/app.py --model work/runs/sft-on-cpt/final         # local checkpoint
    MODEL_ID=<user>/qwen2.5-0.5b-urdu-chat python demo/app.py  # Hub model (what the Space uses)

* Streams tokens as they are generated.
* Urdu input is normalised with the Assignment 1 normaliser (same as the training data).
* Text direction follows each paragraph (CSS unicode-bidi: plaintext), so Urdu renders RTL and
  English LTR, including mixed conversations.
"""
import argparse
import inspect
import os
import re
import sys
from threading import Thread

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from data_prep.normalize import normalize
except ImportError:          # Space layout: normalize.py copied next to app.py
    from normalize import normalize
try:
    from data_prep.common import SYSTEM_PROMPT
except ImportError:
    SYSTEM_PROMPT = ("You are a helpful bilingual assistant. Always reply in the language of the user's request: "
                     "Urdu for Urdu, English for English. "
                     "آپ ایک مددگار دو لسانی معاون ہیں۔ اردو سوال کا جواب اردو میں اور انگریزی سوال کا جواب انگریزی میں دیں۔")

try:
    from train import device
except ImportError:          # Space layout: only app.py is deployed
    class device:            # noqa: N801  minimal stand-in for train.device
        @staticmethod
        def torch_device():
            if torch.cuda.is_available():
                return "cuda"
            return "mps" if torch.backends.mps.is_available() else "cpu"

        @staticmethod
        def inference_dtype():
            return torch.float32 if device.torch_device() == "cpu" else torch.float16

ARABIC = re.compile(r"[؀-ۿ]")
CSS = """
.message, .message *, textarea { unicode-bidi: plaintext; text-align: start; }
.message { font-size: 1.05rem; line-height: 1.9; }
"""
EXAMPLES = [
    "پاکستان کے تین بڑے دریاؤں کے نام بتائیں۔",
    "علامہ اقبال کون تھے؟ مختصر تعارف لکھیں۔",
    "درج ذیل انگریزی جملے کا اردو میں ترجمہ کریں: Knowledge is a treasure that never runs out.",
    "Give me three tips for preparing for an exam.",
    "Translate the following Urdu text into English: صبح کی سیر صحت کے لیے بہت مفید ہے۔",
]


def load(path):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=device.inference_dtype())
    model = model.to(device.torch_device()).eval()
    return model, tok


def history_to_messages(history):
    msgs = []
    for turn in history:
        if isinstance(turn, dict):                       # messages format (Gradio 5/6)
            content = turn["content"]
            if isinstance(content, list):                # Gradio 6 may send content parts
                content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
            msgs.append({"role": turn["role"], "content": str(content)})
        else:                                            # legacy [user, bot] pairs
            user, bot = turn
            msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": bot or ""}]
    return msgs


def make_chat_fn(model, tok):
    eos = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]

    def chat(message, history, temperature=0.0, max_new_tokens=384):
        if isinstance(message, dict):
            message = message.get("text", "")
        if ARABIC.search(message):
            message = normalize(message)
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + history_to_messages(history)[-8:]
        msgs.append({"role": "user", "content": message})
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        sampling = {"do_sample": True, "temperature": float(temperature), "top_p": 0.9} if temperature > 0 \
            else {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        kwargs = dict(**inputs, streamer=streamer, max_new_tokens=int(max_new_tokens), repetition_penalty=1.1,
                      eos_token_id=eos, pad_token_id=eos[1], **sampling)
        Thread(target=model.generate, kwargs=kwargs, daemon=True).start()
        text = ""
        for piece in streamer:
            text += piece
            yield text

    return chat


def build_demo(model, tok, title="Urdu–English Qwen2.5-0.5B assistant"):
    extra = [gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Temperature (0 = greedy)"),
             gr.Slider(32, 1024, value=384, step=32, label="Max new tokens")]
    kwargs = dict(fn=make_chat_fn(model, tok), title=title, examples=[[e] for e in EXAMPLES],
                  additional_inputs=extra, additional_inputs_accordion="Generation settings",
                  description="Ask in Urdu or English. اردو یا انگریزی میں سوال پوچھیں۔ "
                              "This research model can repeat itself or give incorrect answers.")
    if "type" in inspect.signature(gr.ChatInterface).parameters:   # Gradio 5 needs messages format explicitly
        kwargs["type"] = "messages"
    blocks_kw = {"title": title}
    if "css" in inspect.signature(gr.Blocks).parameters:        # Gradio <= 5; Gradio 6 takes css in launch()
        blocks_kw["css"] = CSS
    with gr.Blocks(**blocks_kw) as demo:
        gr.ChatInterface(**kwargs)
    return demo


def launch_kwargs():
    return {"css": CSS} if "css" in inspect.signature(gr.Blocks.launch).parameters else {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.environ.get("MODEL_ID", "runs/sft-on-cpt/final"))
    p.add_argument("--share", action="store_true", help="temporary public gradio.live link")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    p.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    a = p.parse_args()
    model, tok = load(a.model)
    title = "Urdu–English Qwen2.5-0.5B assistant"
    checkpoint = os.path.basename(os.path.normpath(a.model))
    if re.fullmatch(r"checkpoint-\d+", checkpoint):
        title += f" · {checkpoint}"
    build_demo(model, tok, title).queue().launch(share=a.share, server_name=a.host, server_port=a.port,
                                                **launch_kwargs())


if __name__ == "__main__":
    main()
