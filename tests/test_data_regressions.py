"""Offline checks for the research data boundaries."""
import random

import pytest

from data_prep.common import matches_lang, matches_sft_answer, write_jsonl
from data_prep.decontam import NgramIndex
from data_prep.prompts import load_prompts, translation_source


def prompts():
    return [
        dict(id=f"{task}-{lang}-{i}", task=task, prompt_lang=lang, expected_lang=lang,
             prompt=f"prompt {task} {lang} {i}", reference="answer", source_text="text",
             source=f"flores:{lang}-{i}" if task == "translation" else "other")
        for task in ("qa", "summarization", "translation") for lang in ("ur", "en") for i in range(10)
    ]


def test_snapshot_requires_complete_unique_cells(tmp_path):
    path = tmp_path / "prompts.jsonl"
    with pytest.raises(FileNotFoundError):
        load_prompts(path)
    rows = prompts()
    write_jsonl(path, rows)
    assert translation_source(load_prompts(path)) == "flores"
    for invalid in ([], rows[:-1], rows[:-1] + [rows[0]], rows[:-1] + [dict(rows[-1], reference=" ")],
                    rows[:-1] + [dict(rows[-1], source="opus:1")],
                    rows[:-1] + [dict(rows[-1], expected_lang="ur")]):
        write_jsonl(path, invalid)
        with pytest.raises(ValueError):
            load_prompts(path)


def test_smoke_is_explicit_and_still_checks_a1(tmp_path):
    path = tmp_path / "prompts.jsonl"
    test = tmp_path / "test.txt"
    heldout = " ".join(str(i) for i in range(13))
    test.write_text(heldout + "<|endoftext|>", encoding="utf-8")
    rows = [r for r in prompts() if (r["task"], r["expected_lang"]) != ("summarization", "en")]
    write_jsonl(path, rows)
    with pytest.raises(ValueError):
        load_prompts(path)
    index = NgramIndex.for_cpt(path, test, smoke=True)
    assert index.contaminated("other words " + heldout)


@pytest.mark.parametrize("source", ["flores", "opus"])
def test_cpt_protects_full_heldout_splits(tmp_path, monkeypatch, source):
    from data_prep import sources
    path = tmp_path / "prompts.jsonl"
    test = tmp_path / "test.txt"
    test.write_text("held out A1 text", encoding="utf-8")
    rows = prompts()
    for row in rows:
        if row["task"] == "translation":
            row["source"] = row["source"].replace("flores", source)
    write_jsonl(path, rows)
    monkeypatch.setattr(sources, "xlsum", lambda lang, split: [
        {"text": (lang + " ") * 13, "summary": ("summary " * 13)}])
    monkeypatch.setattr(sources, source + "_pairs", lambda split: [(1, "اردو " * 13, "EnglishPair " * 13)])
    index = NgramIndex.for_cpt(path, test)
    for token in ("urdu", "english", "summary", "اردو", "EnglishPair"):
        assert index.contaminated(token + " " + (token + " ") * 12)
        assert not index.contaminated((token + " ") * 12)


def test_stricter_urdu_threshold_is_specific_to_sft_answers():
    mixed = "ا" * 12 + "a" * 8
    assert matches_lang(mixed, "ur")
    assert not matches_sft_answer(mixed, "ur")
    assert matches_sft_answer("ا" * 13 + "a" * 7, "ur")
    assert matches_sft_answer("English", "en")


def test_no_robots_reused_prompt_id_keeps_distinct_conversations(monkeypatch):
    from data_prep import build_sft

    rows = [
        {"prompt_id": "shared", "category": "QA", "messages": [
            {"role": "user", "content": question}, {"role": "assistant", "content": "Yes."}
        ]}
        for question in ("Is the sky blue?", "Can birds fly?")
    ]
    monkeypatch.setattr(build_sft, "load_dataset", lambda *args, **kwargs: rows)
    full = list(build_sft.load_no_robots(-1, random.Random(0)))
    sample = list(build_sft.load_no_robots(1, random.Random(0)))
    assert len({row["id"] for row in full}) == 2
    assert sample == [full[1]]


def test_sft_rejects_extra_assistant_turn_before_deduplication():
    from data_prep.build_sft import check, ex

    row = ex("What is a cat?", "A small mammal.", "en", "qa", "no_robots", "example")
    row["messages"].append({"role": "assistant", "content": "A pet."})
    seen = set()
    assert check(row, NgramIndex(), seen) == "roles"
    assert not seen
    row["messages"].insert(2, {"role": "user", "content": "What else?"})
    assert check(row, NgramIndex(), seen) is None


def test_fineweb_identity_preserves_disjoint_sets():
    from data_prep.fetch_english import split_for_id
    ids = [f"doc{i}" for i in range(500)]
    assignments = {doc: split_for_id(doc, 50) for doc in ids}
    assert set(assignments.values()) == {"val", "train", "heldout"}
    assert assignments == {doc: split_for_id(doc, 50) for doc in reversed(ids)}


def test_fineweb_stream_writes_independent_validation_and_test(tmp_path, monkeypatch):
    import sys
    from transformers import AutoTokenizer
    from data_prep.common import read_jsonl
    from data_prep.fetch_english import main

    path = tmp_path / "prompts.jsonl"
    test = tmp_path / "test.txt"
    test.write_text("A1 held-out sample", encoding="utf-8")
    write_jsonl(path, [r for r in prompts() if (r["task"], r["expected_lang"]) != ("summarization", "en")])
    stream = [{"id": str(i), "text": f"Text {i}"} for i in range(150)]
    monkeypatch.setattr("data_prep.fetch_english.stream_documents", lambda *args: (row for row in stream))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda model: (
        lambda texts, **kwargs: {"input_ids": [[1] for _ in texts]}))
    monkeypatch.setattr(sys, "argv", ["fetch_english", "--out", str(tmp_path), "--smoke",
                                     "--a1-test", str(test), "--eval-prompts", str(path), "--min-chars", "1",
                                     "--heldout-every", "3", "--heldout-docs", "2", "--target-tokens", "10"])
    main()
    seen = set()
    for split, size in (("train", 10), ("val", 2), ("heldout", 2)):
        ids = {r["id"] for r in read_jsonl(tmp_path / f"{split}.jsonl.gz")}
        assert len(ids) == size and seen.isdisjoint(ids)
        seen.update(ids)


def test_parquet_stream_closes_on_early_exit(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import datasets
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq
    from data_prep.fetch_english import stream_documents

    path = tmp_path / "tiny.parquet"
    pq.write_table(pa.table({"text": ["one", "two"], "id": [1, 2], "extra": ["a", "b"]}), path)
    config = SimpleNamespace(data_files={"train": ["hf://test/1.parquet", "hf://test/2.parquet"]})
    monkeypatch.setattr(datasets, "load_dataset_builder", lambda *a, **kw: SimpleNamespace(config=config))
    fs = Mock()
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda: fs)
    with path.open("rb") as source:
        fs.open.return_value = source
        stream = stream_documents("test", "tiny")
        assert next(stream) == {"text": "one", "id": 1}
        stream.close()
        assert source.closed
    fs.open.assert_called_once_with("hf://test/1.parquet", "rb")
