import json

import pytest

from artifacts import file_digest
from eval.followup import paired, recount
from eval.translation_probe import rephrase, word_forms


def test_exact_paired_changes():
    assert paired({"a"}, {"a"}) == {"gained": 0, "lost": 0, "p": 1}
    assert paired({"a"}, set("abcdef")) == {"gained": 5, "lost": 0, "p": 0.0625}
    assert paired(set("abcdef"), set("fgh")) == {"gained": 2, "lost": 5, "p": 0.453125}


@pytest.mark.parametrize("tag", ["", "fresh"])
def test_recount_blinded_answers(tmp_path, tag):
    prompts = tmp_path / "fresh.jsonl"
    question = {"id": "ur01", "expected_lang": "ur", "task": "read"}
    prompts.write_text(json.dumps(question))
    models = ["base", "final"] if tag else [75, 125]
    item = tag[:1] + question["id"]
    key = tmp_path / ("key.json" if tag else "mapping.json")
    key.write_text(json.dumps({item: {"A": models}}))
    (tmp_path / "passes.json").write_text(json.dumps({item: "A"}))
    for model in models:
        stem = f"{model}-{tag}" if tag else f"fresh-{model}"
        answers = tmp_path / f"{stem}.answers"
        row = dict(question, response="جواب", model=str(model), hit_max=False, loop=False)
        answers.write_text(json.dumps(row))
        meta = {"prompt" if tag else "prompt_sha": file_digest(prompts),
                "output" if tag else "output_sha": file_digest(answers)}
        (tmp_path / f"{stem}.meta.json").write_text(json.dumps(meta))

    names = tuple(map(str, models))
    report = recount(tmp_path, prompts, names, tag)
    for name in names:
        assert report[name]["passed"] == {"ur": 1, "en": 0}
    answers.write_text("tampered")
    with pytest.raises(ValueError, match="Digest mismatch"):
        recount(tmp_path, prompts, names, tag)


def test_rephrase_uses_english_source():
    prompt = rephrase("ترجمہ کریں۔\nOpen the gate.")
    assert prompt == "اردو میں ترجمہ کریں۔\nOpen the gate."
    assert word_forms(prompt) == ["open", "the", "gate"]
    with pytest.raises(ValueError):
        rephrase("ترجمہ کریں۔")
