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
from threading import Lock, Thread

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
.chat-copy-status, .chat-copy-dialog {
  position: fixed; z-index: 10000; padding: 1rem; border-radius: 8px;
  color: white; background: #25252b; font: 1rem/1.5 system-ui;
}
.chat-copy-status { top: 1rem; left: 50%; transform: translateX(-50%); pointer-events: none; }
.chat-copy-dialog { margin: auto; width: min(90vw, 36rem); }
.chat-copy-dialog textarea { width: 100%; height: 40vh; display: block; margin: 1rem 0; color: black; background: white; }
.chat-copy-dialog button { color: inherit; text-decoration: underline; cursor: pointer; }
"""
# The HTTP demo cannot rely on navigator.clipboard. Keep the transcript in the browser.
COPY_CHAT_JS = r"""
async (messages) => {
    const text = (messages ?? []).map(({role, content}) => {
        const body = Array.isArray(content) ? content.map(part => part.text).join("\n") : content;
        return role + ": " + body;
    }).join("\n\n");

    function notify(message) {
        const status = document.createElement("div");
        status.className = "chat-copy-status";
        status.setAttribute("role", "status");
        document.body.append(status);
        status.textContent = message;
        setTimeout(() => status.remove(), 2000);
    }

    if (!text) return notify("No messages to copy");
    if (navigator.clipboard?.writeText) {
        try {
            await navigator.clipboard.writeText(text);
            return notify("Conversation copied");
        } catch {
            // A browser can expose the API but deny this write.
        }
    }

    const previous = document.activeElement;
    const field = document.createElement("textarea");
    field.value = text;
    field.readOnly = true;
    field.style.cssText = "position:fixed;top:0;left:-10000px";
    document.body.append(field);
    field.select();
    let copied = false;
    try {
        copied = document.execCommand("copy");
    } catch {
        // Offer manual copying when both browser methods are unavailable.
    } finally {
        field.remove();
        previous?.focus({preventScroll: true});
    }
    if (copied) return notify("Conversation copied");

    const dialog = document.createElement("dialog");
    dialog.className = "chat-copy-dialog";
    dialog.textContent = "Automatic copy was blocked. Copy the selected conversation manually.";
    field.removeAttribute("style");
    field.setAttribute("aria-label", "Conversation");
    const close = document.createElement("button");
    close.textContent = "Close";
    close.onclick = () => dialog.close();
    dialog.onclose = () => dialog.remove();
    dialog.append(field, close);
    document.body.append(dialog);
    dialog.showModal();
    field.select();
}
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


def make_chat_fn(model, tok, generation_lock=None):
    lock = generation_lock if generation_lock is not None else Lock()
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
        # A tab switch or cancelled stream can leave a generation thread running.
        errors = []

        def generate():
            try:
                with lock:
                    model.generate(**kwargs)
            except Exception as exc:
                errors.append(exc)
                streamer.end()

        Thread(target=generate, daemon=True).start()
        text = ""
        for piece in streamer:
            text += piece
            yield text
        if errors:
            raise RuntimeError("Model generation failed") from errors[0]

    return chat


TITLE = "Urdu–English Qwen2.5-0.5B assistant"
DESCRIPTION = ("Ask in Urdu or English. اردو یا انگریزی میں سوال پوچھیں۔ "
               "This research model can repeat itself or give incorrect answers.")


def render_chat(model, tok, lock, api_name: str, title: str | None = None) -> None:
    sliders = [
        gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Temperature (0 = greedy)", render=False),
        gr.Slider(32, 1024, value=384, step=32, label="Max new tokens", render=False),
    ]
    kwargs = dict(fn=make_chat_fn(model, tok, lock), api_name=api_name, title=title,
                  examples=[[e] for e in EXAMPLES], cache_examples=False,
                  additional_inputs=sliders, additional_inputs_accordion="Generation settings",
                  description=DESCRIPTION if title else None)
    if "type" in inspect.signature(gr.ChatInterface).parameters:   # Gradio 5 needs messages format explicitly
        kwargs["type"] = "messages"
    if "buttons" in inspect.signature(gr.Chatbot).parameters:
        copy = gr.Button("Copy conversation", size="sm", render=False)
        kwargs["chatbot"] = gr.Chatbot(label="Chatbot", buttons=["share", "copy", copy], render=False)
        chat = gr.ChatInterface(**kwargs)
        copy.click(fn=None, inputs=chat.chatbot, js=COPY_CHAT_JS, queue=False)
    else:
        gr.ChatInterface(**kwargs)


def build_demo(model, tok, title: str = TITLE, *, comparisons=(),
               primary_label: str = "Original") -> gr.Blocks:
    lock = Lock()
    blocks_kw = {"title": title}
    if "css" in inspect.signature(gr.Blocks).parameters:        # Gradio <= 5; Gradio 6 takes css in launch()
        blocks_kw["css"] = CSS
    with gr.Blocks(**blocks_kw) as demo:
        if not comparisons:
            render_chat(model, tok, lock, "chat", title)
        else:
            gr.Markdown(f"# {title}")
            gr.Markdown("Each tab keeps its own chat and settings. Try the same question in each tab. "
                        "All models can make mistakes.")
            with gr.Tabs(selected="chat"):
                with gr.Tab(primary_label, id="chat"):
                    render_chat(model, tok, lock, "chat")
                for index, (label, other_model, other_tok) in enumerate(comparisons, start=1):
                    api_name = "compare" if index == 1 else f"compare_{index}"
                    with gr.Tab(label, id=api_name):
                        render_chat(other_model, other_tok, lock, api_name)
    return demo


def launch_kwargs():
    return {"css": CSS} if "css" in inspect.signature(gr.Blocks.launch).parameters else {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.environ.get("MODEL_ID", "runs/sft-on-cpt/final"))
    p.add_argument("--primary-label", help="Title of the first tab")
    p.add_argument("--compare-model", action="append", default=[], help="Additional model folder or Hub ID (repeatable)")
    p.add_argument("--compare-label", action="append", default=[], help="One title per additional model, in order")
    p.add_argument("--share", action="store_true", help="temporary public gradio.live link")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    p.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    a = p.parse_args()
    checkpoint = os.path.basename(os.path.normpath(a.model))
    is_checkpoint = re.fullmatch(r"checkpoint-\d+", checkpoint)
    default_label = checkpoint.replace("-", " ").capitalize() if is_checkpoint else "Original"
    primary_label = default_label if a.primary_label is None else a.primary_label.strip()
    if a.compare_label and len(a.compare_label) != len(a.compare_model):
        p.error("Supply one --compare-label per --compare-model, or omit all comparison labels")
    labels = [label.strip() for label in a.compare_label] or [
        "Comparison" if i == 0 else f"Comparison {i + 1}" for i in range(len(a.compare_model))
    ]
    names = [primary_label, *labels]
    if not all(names) or len({label.casefold() for label in names}) != len(names):
        p.error("Use distinct, nonempty tab titles")
    model, tok = load(a.model)
    comparisons = [(label, *load(path)) for label, path in zip(labels, a.compare_model)]
    title = f"{TITLE} · {checkpoint}" if is_checkpoint and not comparisons else TITLE
    demo = build_demo(model, tok, title, comparisons=comparisons, primary_label=primary_label)
    demo.queue().launch(share=a.share, server_name=a.host, server_port=a.port, **launch_kwargs())


if __name__ == "__main__":
    main()
