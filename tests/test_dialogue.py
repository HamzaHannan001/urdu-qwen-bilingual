"""Replay the conversation pilot without leaking reference answers into model input."""
from collections import Counter
from unittest.mock import Mock

import pytest

from data_prep.common import SYSTEM_PROMPT, read_jsonl
from eval import generate
from train.config import load_config


def test_dialogue_history_follows_each_model_reply(monkeypatch):
    rows = [
        {"expected_lang": "ur", "turns": ["میرا نمبر ۳ ہے۔", "نمبر؟"], "reference": "hidden"},
        {"expected_lang": "en", "turns": ["Monday", "Now Friday", "Which day?"]},
    ]
    batches = []

    def respond(model, tok, prompts, mode, cap, batch, penalty):
        assert (mode, cap, batch, penalty) == ("dialogue", 64, 8, 1.1)
        batches.append(prompts)
        return [{"response": "heard " + p["prompt"], "hit_max": False} for p in prompts]

    monkeypatch.setattr(generate, "generate_all", respond)
    short, long = generate.generate_dialogues(None, None, rows, 64, 8, 1.1)
    assert [len(b) for b in batches] == [2, 2, 1]
    assert short["history"][0]["content"] == "میرا نمبر 3 ہے۔"
    assert batches[1][0]["history"] == short["history"][:2]
    assert batches[2][0]["history"] == long["history"][:4]
    assert [m["content"] for m in long["history"]] == [
        "Monday", "heard Monday", "Now Friday", "heard Now Friday", "Which day?", "heard Which day?"]
    assert long["response"] == "heard Which day?"
    assert "hidden" not in str(batches)
    tok = Mock()
    generate.chat_prompt(tok, "Which day?", long["history"][:4])
    tok.apply_chat_template.assert_called_once_with(
        [{"role": "system", "content": SYSTEM_PROMPT}, *long["history"][:-1]],
        tokenize=False, add_generation_prompt=True)


@pytest.mark.parametrize("turns", [None, "not a list", ["one"], ["one", " "]])
def test_malformed_dialogue(turns):
    with pytest.raises(ValueError, match="user turns"):
        generate.generate_dialogues(None, None, [{"turns": turns}], 64, 8, 1.1)


def test_dialogue_panel_and_recipe():
    rows = list(read_jsonl("eval/dialogue_prompts.jsonl"))
    assert len(rows) == len({r["id"] for r in rows}) == 48
    groups = Counter((r["task"], r["expected_lang"]) for r in rows)
    tasks = ("name", "city", "item", "code", "pet", "change")
    assert groups == {(task, lang): 4 for task in tasks for lang in ("ur", "en")}
    cfg = load_config("configs/sft_chat_followup.yaml")
    assert cfg["model_name_or_path"] is None and cfg["max_train_examples"] is None
    assert cfg["learning_rate"] == 5e-6 and cfg["group_by_length"] is False
    assert cfg["examples_per_step"] == 20 and cfg["num_train_epochs"] == 1
