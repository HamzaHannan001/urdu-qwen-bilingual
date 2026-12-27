"""No credentials or network. Exercise the real score cache and a disposable ledger."""
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from data_prep.common import write_jsonl
from eval import judge, openai_batch as batch, openai_budget as budget


@pytest.fixture
def scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(budget, "LEDGER", tmp_path / "spend.sqlite3")
    monkeypatch.setattr(judge, "judge_keys", lambda: {"openai": "dummy"})
    client = Mock()
    monkeypatch.setattr("openai.OpenAI", Mock(return_value=client))
    client.files.create.return_value.id = "file-1"
    client.batches.create.return_value.id = "batch-1"
    client.batches.retrieve.return_value = SimpleNamespace(
        input_file_id="file-1", status="completed", output_file_id="output", error_file_id=None,
        usage=SimpleNamespace(input_tokens=300, output_tokens=100))
    args = SimpleNamespace(out=tmp_path, gens=tmp_path, workers=1, models=["a", "b"], pair=["a:b"], batch=True)
    for name in args.models:
        write_jsonl(tmp_path / f"{name}.jsonl", [{"id": "p", "task": "qa", "expected_lang": "ur",
                                                "prompt": "سوال", "response": name}])
    return args, judge.OpenAIJudge(judge.DEFAULT_JUDGE["openai"]), client


def committed():
    with budget.ledger() as db:
        return budget.total(db)


def lines(client):
    return [json.loads(line) for line in client.files.create.call_args.kwargs["file"][1].splitlines()]


def result(key, pair=False):
    scores = {"winner": "A"} if pair else dict.fromkeys(judge.CRITERIA, 8)
    message = {"content": json.dumps({**scores, "rationale": "test"})}
    body = {"model": "gpt-6.2-sol", "choices": [{"message": message, "finish_reason": "stop"}]}
    return {"custom_id": key, "response": {"status_code": 200, "body": body}}


def expect_pending(fn, *args):
    with pytest.raises(SystemExit) as exc:
        fn(*args)
    assert exc.value.code == batch.PENDING


@pytest.mark.parametrize("kind", ["pointwise", "pairwise"])
def test_batch_roundtrip_and_resume(scoring, kind):
    args, scorer, client = scoring
    score = getattr(judge, kind)
    expect_pending(score, args, scorer)
    submitted = lines(client)
    assert len(submitted) == 2
    assert client.batches.create.call_args.kwargs["completion_window"] == "24h"
    for item in submitted:
        body = item["body"]
        assert item["url"] == "/v1/chat/completions" and item["method"] == "POST"
        assert body["model"] == "gpt-6.2-sol" and body["reasoning_effort"] == "medium"
        assert body["max_completion_tokens"] == 2048 and "temperature" not in body
        assert body["response_format"]["json_schema"]["strict"]
    held = committed()
    remote = client.batches.retrieve.return_value
    remote.status = "in_progress"
    expect_pending(score, args, scorer)
    assert committed() == held
    remote.status = "completed"
    client.files.content.return_value.content = b"\n".join(
        json.dumps(result(item["custom_id"], kind == "pairwise")).encode() for item in reversed(submitted))
    score(args, scorer)
    score(args, scorer)
    assert committed() == 800 < held
    client.batches.create.assert_called_once()
    rows = judge.current_scores(args.out / f"{kind}.jsonl", args.gens)
    assert len(rows) == 2
    if kind == "pairwise":
        assert {r["order"]: r["result"]["winner_model"] for r in rows} == {"12": "a", "21": "b"}
    else:
        assert all(r["result"]["overall"] == 8 for r in rows)


def test_partial_batch_retries_only_missing_and_preserves_unknown_cost(scoring):
    args, scorer, client = scoring
    expect_pending(judge.pointwise, args, scorer)
    first, second = lines(client)
    remote = client.batches.retrieve.return_value
    remote.status, remote.usage, remote.error_file_id = "expired", None, "errors"
    client.files.content.side_effect = [
        SimpleNamespace(content=json.dumps(result(first["custom_id"])).encode()),
        SimpleNamespace(content=json.dumps({"custom_id": second["custom_id"], "response": None}).encode())]
    held = committed()
    with pytest.raises(SystemExit, match="1 missing"):
        judge.pointwise(args, scorer)
    assert committed() == held
    expect_pending(judge.pointwise, args, scorer)
    assert lines(client) == [second]
    assert committed() > held


def test_uncertain_creation_and_foreign_results_fail_closed(scoring):
    args, scorer, client = scoring
    client.batches.create.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        judge.pointwise(args, scorer)
    held = committed()
    client.batches.list.return_value = []
    with pytest.raises(SystemExit, match="uncertain"):
        judge.pointwise(args, scorer)
    client.batches.list.return_value = [SimpleNamespace(input_file_id="file-1", id="batch-1")]
    client.files.content.return_value.content = json.dumps(result("foreign")).encode()
    with pytest.raises(ValueError, match="custom_id"):
        judge.pointwise(args, scorer)
    assert not (args.out / "pointwise.jsonl").exists()
    assert committed() == held > 0
    client.batches.create.assert_called_once()


def test_budget_is_shared_by_direct_calls_and_other_output_roots(scoring):
    args, scorer, client = scoring
    create = client.chat.completions.create
    create.return_value.usage = SimpleNamespace(prompt_tokens=300, completion_tokens=100)
    create.return_value.model_dump.return_value = result("k")["response"]["body"]
    scorer("test", judge.POINT_SCHEMA)
    assert committed() == 1600
    assert create.call_args.kwargs["service_tier"] == "default"
    budget.reserve(budget.LIMIT - committed())
    args.out = args.out / "other"
    with pytest.raises(SystemExit, match="budget exceeded"):
        judge.pointwise(args, scorer)
    with pytest.raises(SystemExit, match="budget exceeded"):
        scorer("test", judge.POINT_SCHEMA)
    client.files.create.assert_not_called()
    create.assert_called_once()


def test_concurrent_reservations_and_ambiguous_direct_charge(scoring):
    _, scorer, client = scoring
    client.chat.completions.create.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        scorer("test", judge.POINT_SCHEMA)
    held = committed()
    assert held > 0

    def attempt(_):
        try:
            budget.reserve(budget.LIMIT // 2)
            return True
        except SystemExit:
            return False

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert sum(pool.map(attempt, range(3))) == 1
    assert committed() == held + budget.LIMIT // 2
    with pytest.raises(SystemExit, match="No verified price"):
        budget.cost("unknown", 1, 1, batch=True)


def test_rejected_submission_releases_hold_and_allows_retry(scoring):
    args, scorer, client = scoring
    rejection = RuntimeError("rejected")
    rejection.status_code = 403
    client.batches.create.side_effect = rejection
    with pytest.raises(RuntimeError):
        judge.pointwise(args, scorer)
    assert committed() == 0
    client.batches.create.side_effect = None
    expect_pending(judge.pointwise, args, scorer)
    args.batch = False
    with pytest.raises(SystemExit, match="pending"):
        judge.pairwise(args, judge.MockJudge())


def test_changed_settings_cannot_collect_pending_job(scoring):
    args, scorer, client = scoring
    expect_pending(judge.pointwise, args, scorer)
    scorer.effort = "low"
    with pytest.raises(SystemExit, match="inputs changed"):
        judge.pointwise(args, scorer)
    client.batches.retrieve.assert_not_called()
    client.batches.create.assert_called_once()


def test_interrupted_upload_does_not_block_retry(scoring):
    args, scorer, client = scoring
    client.files.create.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        judge.pointwise(args, scorer)
    assert committed() == 0
    client.files.create.side_effect = None
    expect_pending(judge.pointwise, args, scorer)
