"""Stage 4 can be exercised offline with small, deliberately identical answers."""
import json
from types import SimpleNamespace

import pytest

from data_prep.common import read_jsonl, write_jsonl
from eval import aggregate, judge


def response(pid="p", **changes):
    return {"id": pid, "task": "qa", "expected_lang": "en", "prompt": "A question?",
            "reference": "A reference.", "response": "Same answer.", **changes}


@pytest.fixture
def run(tmp_path):
    for name in ("cpt", "base"):
        write_jsonl(tmp_path / f"{name}.jsonl", [response()])
    return SimpleNamespace(out=tmp_path, gens=tmp_path, workers=1, models=["cpt", "base"],
                           pair=["cpt:base"], n=2, seed=1)


def test_identical_outputs_keep_both_models_and_orders_on_resume(run):
    scorer = judge.MockJudge()
    for _ in range(2):
        judge.pointwise(run, scorer)
        judge.pairwise(run, scorer)
    points = run.out / "pointwise.jsonl"
    pairs = run.out / "pairwise.jsonl"
    assert len(list(read_jsonl(points))) == len(list(read_jsonl(pairs))) == 2
    assert set(aggregate.load_pointwise(points)) == {"cpt", "base"}
    assert aggregate.pairwise_section(pairs)[1]["cpt:base"]["consistent_ties"] == 1


def test_changed_inputs_and_rubric_require_rescoring(run, monkeypatch):
    scorer = judge.MockJudge()
    run.models = ["cpt"]
    judge.pointwise(run, scorer)
    points = run.out / "pointwise.jsonl"
    for changes in ({"prompt": "Other?"}, {"reference": "Changed."}, {"response": "New."}):
        write_jsonl(run.gens / "cpt.jsonl", [response(**changes)])
        assert not aggregate.load_pointwise(points, run.gens)
        judge.pointwise(run, scorer)
        assert aggregate.load_pointwise(points, run.gens)["cpt"]["p"]
    monkeypatch.setattr(judge, "RUBRIC", judge.RUBRIC + " Different rubric.")
    assert not aggregate.load_pointwise(points, run.gens)
    judge.pointwise(run, scorer)
    assert len({r["key"] for r in read_jsonl(points)}) == 5


def test_mixed_judges_fail_before_scoring(run):
    judge.pointwise(run, judge.MockJudge())
    other = judge.MockJudge()
    other.model = "another"
    with pytest.raises(ValueError, match="judge"):
        judge.pairwise(run, other)


def test_inconsistent_prompts_rejected(run):
    write_jsonl(run.gens / "base.jsonl", [response(prompt="Unrelated?")])
    with pytest.raises(ValueError, match="prompt"):
        judge.pairwise(run, judge.MockJudge())


def test_one_order_cannot_be_counted_as_a_complete_pair(run):
    judge.pairwise(run, judge.MockJudge())
    path = run.out / "pairwise.jsonl"
    write_jsonl(path, [next(read_jsonl(path))])
    md, pairs = aggregate.pairwise_section(path)
    assert pairs["cpt:base"]["prompts"] == 0
    assert pairs["cpt:base"]["win_rate"] is None
    assert pairs["cpt:base"]["incomplete"] == 1
    assert "incomplete" in md.lower()


def scores(value, ids):
    return {i: {"expected_lang": "en", "result": {"overall": value}} for i in ids}


@pytest.mark.parametrize("diff, outcome", [(-2, "direct SFT"), (2, "CPT→SFT"), (0, "no significant")])
def test_report_uses_signed_difference_and_actual_n(diff, outcome):
    points = {"a": scores(5 + diff, range(8)), "b": scores(5, range(8))}
    md, stats = aggregate.rq2_section(points, {}, {}, "a", "b", "ur")
    assert stats["n"] == 8
    assert outcome in md.splitlines()[-1]
    assert "60" not in md.splitlines()[-1]


def test_missing_and_partial_scores(run):
    points = {"a": scores(5, [1]), "b": scores(3, [2])}
    md, stats = aggregate.rq2_section(points, {}, {}, "a", "b", "ur")
    assert stats["n"] == 0 and "no matched" in md.lower()
    points["a"].update(scores(5, [2]))
    md, stats = aggregate.rq2_section(points, {}, {}, "a", "b", "ur")
    assert stats["n"] == 1 and "partial" in md.lower()


def test_preserve_annotated_worksheets(run):
    judge.pointwise(run, judge.MockJudge())
    for name in ("spot_check.md", "failure_candidates.md"):
        (run.out / name).write_text("My annotations")
    judge.spotcheck(run)
    aggregate.failure_candidates(run.out, {}, [], None, 1)
    for name in ("spot_check.md", "failure_candidates.md"):
        assert (run.out / name).read_text() == "My annotations"


def test_legacy_cache_rejected_before_api_calls(run):
    write_jsonl(run.out / "pointwise.jsonl", [{"key": "old", "judge": "mock"}])
    scorer = judge.MockJudge()
    with pytest.raises(ValueError, match="Legacy judge cache"):
        judge.pointwise(run, scorer)
    assert scorer.usage["calls"] == 0


def test_failed_retry_and_old_pairwise_answers_are_excluded(run):
    judge.pointwise(run, judge.MockJudge())
    judge.pairwise(run, judge.MockJudge())
    path = run.out / "pointwise.jsonl"
    rows = list(read_jsonl(path))
    write_jsonl(path, [*rows, {**rows[-1], "result": {"error": "refusal"}}])
    assert len(aggregate.load_pointwise(path, run.gens)) == 1
    retry = judge.MockJudge()
    judge.pointwise(run, retry)
    assert retry.usage["calls"] == 1
    assert len(aggregate.load_pointwise(path, run.gens)) == 2
    write_jsonl(run.gens / "cpt.jsonl", [response(response="Updated")])
    pair_path = run.out / "pairwise.jsonl"
    assert not aggregate.pairwise_section(pair_path, run.gens)[1]
    judge.pairwise(run, retry)
    assert aggregate.pairwise_section(pair_path, run.gens)[1]["cpt:base"]["prompts"] == 1


def test_ppl_context_skips_cache_metadata(tmp_path):
    (tmp_path / "ppl").mkdir()
    payload = {"_model": "test", "_cache": {}, "ur": {"context": 1024, "bpb": 2, "ppl": 20}}
    (tmp_path / "ppl" / "test.json").write_text(json.dumps(payload))
    md, _ = aggregate.ppl_section(tmp_path, ["test"])
    assert "1024" in md


def test_refusals_report_incomplete_and_retry(run):
    class Refusal(judge.MockJudge):
        def __call__(self, message, schema):
            return {"error": "refusal"}

    for score in (judge.pointwise, judge.pairwise):
        with pytest.raises(SystemExit, match="2 judgements failed"):
            score(run, Refusal())
        score(run, judge.MockJudge())
    assert len(judge.current_scores(run.out / "pointwise.jsonl", run.gens)) == 2
    assert len(judge.current_scores(run.out / "pairwise.jsonl", run.gens)) == 2
