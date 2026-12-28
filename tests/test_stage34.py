"""Stage 3+4 checks. Unit tests always run; run checks need --work <dir> (smoke_stage34.sh)."""
import json
import math
import os

import pytest

from data_prep.common import read_jsonl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONV = [{"role": "system", "content": "sys"}, {"role": "user", "content": "سلام، کیا حال ہے؟"},
        {"role": "assistant", "content": "میں ٹھیک ہوں۔\n\nShukriya!"}, {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello there."}]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")


# --- unit tests ----------------------------------------------------------------
def test_chatml_matches_tokenizer_template(tok):
    from train.sft import render_chatml, encode_chat
    text, _ = render_chatml(CONV)
    assert text == tok.apply_chat_template(CONV, tokenize=False)
    enc = encode_chat(CONV, tok, 4096)
    assert enc["input_ids"] == tok(text, add_special_tokens=False)["input_ids"]


def test_loss_only_on_assistant_tokens(tok):
    from train.sft import encode_chat
    enc = encode_chat(CONV, tok, 4096)
    trained = tok.decode([i for i, l in zip(enc["input_ids"], enc["labels"]) if l != -100])
    assert trained == "میں ٹھیک ہوں۔\n\nShukriya!<|im_end|>Hello there.<|im_end|>"
    short = encode_chat(CONV, tok, 10)
    assert len(short["input_ids"]) == len(short["labels"]) == short["length"] == 10


def test_pad_collator():
    from train.sft import PadCollator
    b = PadCollator(pad_id=0)([{"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}, {"input_ids": [8], "labels": [8]}])
    assert b["input_ids"].shape == (2, 8)                     # padded to a multiple of 8
    assert b["labels"][1, 1:].eq(-100).all() and b["attention_mask"].sum() == 4


@pytest.mark.parametrize("batch_size", [1, 2])
def test_assistant_logits_preserve_loss_and_gradients(batch_size):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from train.sft import PadCollator

    rows = [
        {"input_ids": [1, 2, 3, 4, 5, 6, 7, 8], "labels": [-100, -100, 3, 4, -100, -100, 7, 8]},
        {"input_ids": [2, 3, 4, 5, 6], "labels": [-100, -100, -100, 5, 6]},
    ][:batch_size]
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=16, hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1))
    full = PadCollator(0)(rows)
    compact = PadCollator(0, assistant_logits_only=True)(rows)
    torch.testing.assert_close(full["input_ids"], compact["input_ids"])
    torch.testing.assert_close(full["attention_mask"], compact["attention_mask"])
    assert compact["logits_to_keep"].numel() < full["input_ids"].shape[1]
    expected = model(**full).loss
    expected.backward()
    gradients = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    actual = model(**compact).loss
    actual.backward()
    torch.testing.assert_close(actual, expected)
    for parameter, gradient in zip(model.parameters(), gradients):
        torch.testing.assert_close(parameter.grad, gradient)


def test_rouge_l_unicode():
    from eval.auto_metrics import rouge_l, lcs_len, has_loop
    assert lcs_len("a b c d".split(), "a c d".split()) == 3
    assert rouge_l("لاہور ایک بڑا شہر ہے", "لاہور ایک بڑا شہر ہے") == 1.0   # Urdu is not dropped
    assert 0 < rouge_l("لاہور بڑا شہر", "لاہور ایک بڑا شہر ہے") < 1
    assert has_loop("یہ ایک جملہ ہے " * 6) and not has_loop("The quick brown fox jumps over the lazy dog.")


def test_bootstrap_ci():
    from eval.aggregate import bootstrap_ci
    m, lo, hi = bootstrap_ci([1, 2, 3, 4, 5] * 10)
    assert m == 3 and lo < 3 < hi
    assert bootstrap_ci([]) == (None, None, None)


def test_mock_judge_language_consistency():
    from eval.judge import MockJudge, point_message, POINT_SCHEMA
    row = {"task": "qa", "expected_lang": "ur", "prompt": "سوال", "reference": None}
    good = MockJudge()(point_message({**row, "response": "یہ اردو میں جواب ہے"}), POINT_SCHEMA)
    bad = MockJudge()(point_message({**row, "response": "This is English."}), POINT_SCHEMA)
    assert good["language_consistency"] > bad["language_consistency"]


def test_fewshot_cut():
    from eval.generate import cut_fewshot
    assert cut_fewshot("Answer here.\n\n### Instruction:\nnext") == "Answer here."


# --- run checks (need --work) ----------------------------------------------------
def _j(work, *p):
    return json.load(open(os.path.join(work, *p), encoding="utf-8"))


def test_sft_run(work):
    s = _j(work, "runs/tiny-sft-cpt/sft_summary.json")
    assert s["examples_per_step"] == 4 and s["grad_accum"] == 2
    assert s["before"]["eval_ur_loss"] > s["after"]["eval_ur_loss"]
    assert "eval_en_loss" in s["after"] and len(s["samples"]) == 4
    assert 0 < s["assistant_token_share"] < 1
    state = _j(work, "runs/tiny-sft-cpt/checkpoint-8/trainer_state.json")
    assert state["global_step"] == 8                          # resumed from checkpoint-6
    final = os.path.join(work, "runs/tiny-sft-cpt/final")
    gc = _j(work, "runs/tiny-sft-cpt/final/generation_config.json")
    assert gc["eos_token_id"] == [151645, 151643]              # stops at <|im_end|>
    assert _j(work, "runs/tiny-sft-cpt/final/tokenizer_config.json")["eos_token"] == "<|im_end|>"
    assert os.path.exists(os.path.join(final, "README.md"))    # model card from push_model --card-only


def test_sft_base_and_lora(work):
    assert _j(work, "runs/tiny-sft-base/sft_summary.json")["model_name_or_path"].endswith("tiny-qwen")
    lora = os.path.join(work, "runs/tiny-sft-lora/final")
    assert os.path.exists(os.path.join(lora, "model.safetensors"))
    assert not os.path.exists(os.path.join(lora, "adapter_config.json"))
    b = _j(work, "runs/tiny-sft-cpt-benchmark/sft_summary.json")["benchmark"]
    assert b["approx_tokens_per_sec"] > 0 and b["hours_per_epoch"] >= 0


def test_perplexity(work):
    r = _j(work, "results/ppl/abl-u75.json")
    for d in ("ur", "en_fineweb", "en_wikitext"):
        assert math.isfinite(r[d]["ppl"]) and r[d]["bpb"] > 0 and r[d]["scored_tokens"] > 1000
    # CPT on Urdu must beat the untrained tiny model on Urdu
    assert r["ur"]["ppl"] < _j(work, "results/ppl/base.json")["ur"]["ppl"]


def test_strided_equals_full_forward(work):
    """With context >= sequence length, the strided NLL must equal one plain forward pass."""
    import torch
    from eval.models import load
    from eval.perplexity import strided_nll
    model, tok = load(os.path.join(work, "tiny-qwen"))
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    ids = torch.tensor([eos] + tok("لاہور پاکستان کا ایک بڑا شہر ہے۔ " * 8, add_special_tokens=False)["input_ids"])
    nll_a, n_a = strided_nll(model, ids, eos, context=4096, stride=4096, batch_size=1)
    nll_b, n_b = strided_nll(model, ids, eos, context=32, stride=16, batch_size=3)
    ids = ids.to(model.device)
    with torch.no_grad():
        logits = model(ids[None]).logits[0, :-1]
    ref = torch.nn.functional.cross_entropy(logits.float(), ids[1:], reduction="sum").item()
    assert n_a == len(ids) - 1 and abs(nll_a - ref) < 1e-3 * abs(ref)
    assert n_b == n_a                                          # every token scored exactly once


def test_generations(work):
    prompts = list(read_jsonl(os.path.join(work, "eval/prompts.jsonl")))
    for name in ("sft-on-cpt", "sft-on-base", "base"):
        rows = list(read_jsonl(os.path.join(work, f"results/generations/{name}.jsonl")))
        assert [r["id"] for r in rows] == [p["id"] for p in prompts]
        assert all(r["new_tokens"] <= 12 for r in rows)
    fs = list(read_jsonl(os.path.join(work, "results/generations/base.jsonl")))
    assert all("### Instruction" not in r["response"] for r in fs) and fs[0]["mode"] == "fewshot"


def test_auto_metrics(work):
    a = _j(work, "results/auto_metrics.json")
    assert set(a) == {"sft-on-cpt", "sft-on-base", "base"}
    o = a["sft-on-cpt"]
    assert 0 <= o["overall"]["lang_match"] <= 1 and "translation-ur" in o["by_cell"]
    assert "to_en" in o["corpus_chrf"] and "chrf" in o["by_cell"]["translation-en"]


def test_judge_and_aggregate(work):
    n = sum(1 for _ in read_jsonl(os.path.join(work, "eval/prompts.jsonl")))
    point = list(read_jsonl(os.path.join(work, "results/judge/pointwise.jsonl")))
    assert len(point) == 3 * n                                 # second run hit the cache only
    pair = list(read_jsonl(os.path.join(work, "results/judge/pairwise.jsonl")))
    assert len(pair) == 2 * 2 * n and {p["order"] for p in pair} == {"12", "21"}
    md = open(os.path.join(work, "results/report_tables.md"), encoding="utf-8").read()
    for section in ("Perplexity", "RQ1", "Automatic metrics", "LLM-as-a-judge", "Pairwise", "RQ2"):
        assert section in md, section
    for fig in ("rq1_tradeoff.png", "judge_scores.png", "sft_curves.png"):
        assert os.path.exists(os.path.join(work, "results/figs", fig))
    s = _j(work, "results/summary.json")
    assert s["rq2"]["n"] == n and s["rq2"]["p_bootstrap"] is not None
    assert os.path.exists(os.path.join(work, "results/failure_candidates.md"))
    assert os.path.exists(os.path.join(work, "results/judge/spot_check.md"))


def test_demo_builds_and_streams(work):
    import sys
    sys.path.insert(0, os.path.join(ROOT, "demo"))
    import app
    model, tok = app.load(os.path.join(work, "runs/tiny-sft-cpt/final"))
    demo = app.build_demo(model, tok)
    assert demo is not None
    assert_copy_bindings(app, demo, 1)
    chunks = list(app.make_chat_fn(model, tok)("پاکستان  کا دارالحکومت؟", [], 0.0, 8))
    assert chunks and isinstance(chunks[-1], str)


@pytest.mark.parametrize("count", [2, 3])
def test_demo_comparison_separates_chats_and_controls(monkeypatch, count):
    from demo import app

    bindings = []

    def fake_chat(model, tokenizer, lock):
        bindings.append((model, tokenizer, lock))

        def reply(message, history, temperature, max_new_tokens):
            yield model

        return reply

    monkeypatch.setattr(app, "make_chat_fn", fake_chat)
    models = [("Bilingual", "150", "tok1"), ("Conversation", "225", "tok2"), ("Original", "125", "tok3")][:count]
    demo = app.build_demo("150", "tok1", primary_label="Bilingual", comparisons=models[1:])
    assert [(m, t) for m, t, _ in bindings] == [(m, t) for _, m, t in models]
    assert all(lock is bindings[0][2] for _, _, lock in bindings)
    components = demo.config["components"]
    assert [c["props"]["label"] for c in components if c["type"] == "tabitem"] == [name for name, _, _ in models]
    assert next(c["props"]["selected"] for c in components if c["type"] == "tabs") == "chat"
    assert len({c["id"] for c in components if c["type"] == "chatbot"}) == count
    assert len({c["id"] for c in components if c["type"] == "slider"}) == 2 * count
    assert set(["chat", "compare", "compare_2"][:count]) <= {d["api_name"] for d in demo.config["dependencies"]}
    assert_copy_bindings(app, demo, count)


@pytest.mark.parametrize("labels", [["Only one"], ["", "Third"], ["First", "Third"], ["Second", " second "]])
def test_demo_rejects_ambiguous_labels_before_loading(monkeypatch, labels):
    from demo import app

    argv = ["app.py", "--primary-label", "First", "--compare-model", "two", "--compare-model", "three"]
    for label in labels:
        argv.extend(["--compare-label", label])
    monkeypatch.setattr(app.sys, "argv", argv)
    monkeypatch.setattr(app, "load", lambda path: pytest.fail(f"loaded {path}"))
    with pytest.raises(SystemExit) as exc:
        app.main()
    assert exc.value.code == 2


def assert_copy_bindings(app, demo, count):
    import inspect

    if "buttons" not in inspect.signature(app.gr.Chatbot).parameters:
        return  # Gradio 5 lacks custom toolbar actions.
    config = demo.config
    actions = [d for d in config["dependencies"] if d.get("js") == app.COPY_CHAT_JS]
    assert len(actions) == count
    for chat in [c for c in config["components"] if c["type"] == "chatbot"]:
        buttons = chat["props"]["buttons"]
        assert "copy" in buttons and "copy_all" not in buttons
        button, = [b for b in buttons if isinstance(b, dict) and b["value"] == "Copy conversation"]
        action, = [d for d in actions if tuple(d["targets"][0]) == (button["id"], "click")]
        assert action["inputs"] == [chat["id"]]
        assert not action["backend_fn"] and not action["queue"]
