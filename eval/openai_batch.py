"""Submit or collect one OpenAI batch for a judge score file."""
import json
from pathlib import Path

from eval import openai_budget as budget

ENDPOINT = "/v1/chat/completions"
PENDING = 75


def submit(client, scope: str, bodies: dict):
    payload = b"".join(
        (json.dumps({"custom_id": key, "method": "POST", "url": ENDPOINT, "body": body},
                    ensure_ascii=False) + "\n").encode()
        for key, body in bodies.items()
    )
    charge = budget.reserve(sum(budget.estimate(b, batch=True) for b in bodies.values()),
                            scope, list(bodies))
    try:
        upload = client.files.create(file=("judge.jsonl", payload, "application/jsonl"), purpose="batch")
        with budget.ledger() as db:
            db.execute("UPDATE charges SET input_file=? WHERE id=?", (upload.id, charge))
    except BaseException:
        budget.settle(charge, 0)  # Even an interrupted file upload precedes inference.
        raise
    # A timeout during create is ambiguous. Keep the reservation and identify the
    # remote job by its unique uploaded file instead of submitting a second time.
    with budget.submitting(charge):
        batch = client.batches.create(input_file_id=upload.id, endpoint=ENDPOINT, completion_window="24h")
    remember(charge, batch.id)
    print(f"Submitted {len(bodies)} requests as {batch.id}. Rerun the same command to collect.")
    raise SystemExit(PENDING)


def remember(charge: int, batch_id: str):
    with budget.ledger() as db:
        db.execute("UPDATE charges SET batch_id=? WHERE id=?", (batch_id, charge))


def collect(client, entry, model: str, ids: set[str], save):
    batch_id = entry["batch_id"]
    if not batch_id:
        file_id = entry["input_file"]
        batch_id = next((b.id for b in client.batches.list() if file_id and b.input_file_id == file_id), None)
        if not batch_id:
            raise SystemExit(f"Submission uncertain for file {file_id}. Check OpenAI Batches before retrying.")
        remember(entry["id"], batch_id)
    batch = client.batches.retrieve(batch_id)
    if batch.input_file_id != entry["input_file"]:
        raise ValueError("Batch input file does not match the saved submission.")
    print(f"Batch {batch_id}: {batch.status}")
    if batch.status not in {"completed", "expired", "cancelled", "failed"}:
        raise SystemExit(PENDING)

    results = {}
    for file_id in (batch.output_file_id, batch.error_file_id):
        if not file_id:
            continue
        for line in client.files.content(file_id).content.splitlines():
            row = json.loads(line)
            key = row["custom_id"]
            if key not in ids or key in results:
                raise ValueError("Unexpected or duplicate batch custom_id.")
            response = row.get("response") or {}
            results[key] = response.get("body") if response.get("status_code") == 200 else None

    usage = getattr(batch, "usage", None)
    actual = None
    if usage and usage.input_tokens > 0:
        actual = budget.cost(model, usage.input_tokens, usage.output_tokens, batch=True)
    elif batch.status == "failed" and not results:
        actual = 0  # Batch validation failed before execution.
    failed = 0
    for key in ids:
        failed += not save(key, results.get(key))
    budget.settle(entry["id"], actual)
    if failed:
        raise SystemExit(f"{failed} missing or failed judgments. Inspect {batch_id} before retrying.")


def run(client, path, model, bodies, missing, save):
    scope = str(Path(path).resolve())
    entry = budget.pending(scope)
    if entry:
        ids = set(json.loads(entry["request_ids"]))
        if not ids.issubset(bodies) or not missing.issubset(ids):
            raise SystemExit("Pending batch inputs changed. Restore the original generations and settings.")
        collect(client, entry, model, ids, save)
    elif missing:
        submit(client, scope, {key: bodies[key] for key in bodies if key in missing})
