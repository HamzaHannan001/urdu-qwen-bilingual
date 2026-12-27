"""Stage 1 checks. Unit tests always run; output checks need --work <dir>."""
import json
import os
import pytest
from pathlib import Path

from datasets import Dataset, load_from_disk

from data_prep.build_mixture import pack, take
from data_prep.common import detect_lang, matches_lang, matches_sft_answer, read_jsonl
from data_prep.decontam import NgramIndex
from data_prep.normalize import normalize
from data_prep.prompts import load_prompts


# --- unit tests ----------------------------------------------------------------
def test_normalize_idempotent_and_folds_arabic_letters():
    s = "كتاب  ي  ه ١٢٣"
    once = normalize(s)
    assert once == normalize(once)
    assert "ک" in once and "ی" in once and "123" in once


def test_detect_lang():
    assert detect_lang("یہ ایک اردو جملہ ہے") == "ur"
    assert detect_lang("This is an English sentence") == "en"
    assert detect_lang("Excel میں results دیکھیں اور tokenizer چلائیں") == "mixed"


def test_matches_lang():
    assert matches_lang("آشر (Usher) گلوکار ہے جس کا پہلا گانا Confessions تھا۔", "ur")
    assert not matches_lang("Sure, here is a ghazal: کہیں ہوش ہے", "en")
    assert matches_lang("درج ذیل جملے کا اردو میں ترجمہ کریں: Most people think health matters", "ur", "prompt")


def test_ngram_index():
    idx = NgramIndex(n=3)
    idx.add("the quick brown fox jumps")
    assert idx.contaminated("a quick brown fox appears")
    assert not idx.contaminated("quick red fox")


def test_take_is_prefix_of_fixed_permutation():
    ds = Dataset.from_dict({"n_tokens": [10] * 100})
    small, _ = take(ds, 200, seed=7)
    large, _ = take(ds, 500, seed=7)
    s = small._indices.column(0).to_pylist() if small._indices else None
    l = large._indices.column(0).to_pylist() if large._indices else None
    assert s == l[: len(s)]


def test_pack_across_document_chunks_and_enforce_budget():
    ds = Dataset.from_dict({"input_ids": [[i] for i in range(2050)], "n_tokens": [1] * 2050})
    blocks = pack(ds, 1024, max_blocks=2)
    assert blocks[:]["input_ids"] == [list(range(1024)), list(range(1024, 2048))]
    assert len(pack(ds, 1024, max_blocks=1)) == 1
    with pytest.raises(SystemExit, match="Insufficient tokens"):
        take(ds, 2051, seed=7)


# --- output checks -------------------------------------------------------------
def _stats(work, name):
    return json.loads((Path(work) / "data" / name).read_text(encoding="utf-8"))


def test_eval_prompts(work):
    smoke = _stats(work, "urdu/prepare_stats.json")["smoke"]
    load_prompts(Path(work) / "eval/prompts.jsonl", smoke=smoke)


def test_english_splits(work):
    stats = _stats(work, "english/fetch_stats.json")
    seen = set()
    for split in ("train", "val", "heldout"):
        rows = read_jsonl(Path(work) / "data/english" / f"{split}.jsonl.gz")
        ids = set()
        for row in rows:
            assert row["text"].strip() and row["id"] not in seen
            ids.add(row["id"])
        assert len(ids) == stats[split]["docs"] > 0
        seen.update(ids)


def test_prepare_urdu(work):
    st = _stats(work, "urdu/prepare_stats.json")
    fertility = _stats(work, "reports/fertility.json")
    assert fertility["qwen"]["tokens_per_word"] > 0 and fertility["documents"] == st["test"]["documents"]
    for split in ("val", "test"):
        rows = read_jsonl(Path(work) / "data/urdu" / f"{split}.jsonl.gz")
        assert sum(1 for _ in rows) == st[split]["documents"] > 0
    t = st["train"]
    if st["smoke"]:            # fake smoke corpus with injected copies
        assert t["leak_vs_heldout"] >= 8, t       # 10 injected test->train copies
        assert t["near_dup"] + t["exact_dup"] >= 16, t  # 20 injected train->train copies
    else:                                         # real A1 splits
        assert (st["val"]["documents"], st["test"]["documents"]) == (2373, 2373)
    ids = [r["id"] for r in read_jsonl(os.path.join(work, "data/urdu/train.jsonl.gz"))]
    assert len(ids) == len(set(ids)) == t["kept_docs"] > 0


def test_mixtures(work):
    m = os.path.join(work, "data/mixtures")
    names = [d for d in os.listdir(m) if os.path.exists(os.path.join(m, d, "mixture_stats.json"))]
    smoke = _stats(work, "urdu/prepare_stats.json")["smoke"]
    if smoke:
        required = {"u75_1M", "u50_0.5M"}
    else:
        from run import ABL_RATIOS, BUDGETS
        inputs = json.loads(Path(work, "data_inputs.json").read_text())
        budget = BUDGETS[inputs.get("budget", "standard")]
        expected = {budget.main_mix: (budget.main, 0.75)}
        expected.update({budget.mixture(r): (budget.comparison, r / 100) for r in ABL_RATIOS})
        required = set(expected)
    assert required.issubset(names), required.difference(names)
    for name in names:
        st = json.load(open(os.path.join(m, name, "mixture_stats.json")))
        if not smoke and name in required:
            assert (st["requested_total_tokens"], st["requested_urdu_ratio"]) == expected[name]
        assert abs(st["realized_urdu_ratio"] - st["requested_urdu_ratio"]) < 0.05, st
        ds = load_from_disk(os.path.join(m, name))
        assert len(ds) == st["blocks"] == st["requested_total_tokens"] // 1024 > 0
        assert len(ds) * 1024 == st["packed_tokens"]
        assert all(len(x) == 1024 for x in ds[:20]["input_ids"])
    assert len(load_from_disk(os.path.join(m, "val_ur"))) > 0
    assert len(load_from_disk(os.path.join(m, "val_en"))) > 0


def test_sft(work):
    stats = _stats(work, "sft/sft_stats.json")
    rows = []
    for split in ("train", "val"):
        part = list(read_jsonl(Path(work) / "data/sft" / f"{split}.jsonl"))
        assert len(part) == stats[split] > 0
        rows.extend(part)
    assert rows and len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        roles = [m["role"] for m in r["messages"]]
        assert roles[0] == "system" and roles[1] == "user" and roles[-1] == "assistant"
        assert all(a != b for a, b in zip(roles[1:], roles[2:]))
        assert all(matches_sft_answer(m["content"], r["lang"]) for m in r["messages"] if m["role"] == "assistant")
        assert r["n_tokens"] <= 1536
    assert {"ur", "en"} <= {r["lang"] for r in rows}
