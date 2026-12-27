"""Shared OpenAI judge spending in integer microdollars, including pending work."""
import json
import sqlite3
from contextlib import closing, contextmanager
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

# Independent of experiment --root and --out. Retain across runs and retries.
LEDGER = Path(__file__).resolve().parents[1] / "work" / "judge-spend.sqlite3"
LIMIT = 15_000_000
MAX_COMPLETION = 2048  # Includes reasoning tokens.
# Standard USD per million tokens. Batch costs half. Ignore possible cache discounts.
RATES = {"gpt-6.2-sol": (2, 10), "gpt-4.1": (2, 8), "gpt-4.1-mini": (0.40, 1.60),
         "gpt-4o": (2.50, 10), "gpt-4o-mini": (0.15, 0.60)}


def cost(model: str, inputs: int, outputs: int, *, batch: bool) -> int:
    if model not in RATES:
        raise SystemExit(f"No verified price for {model}. Add rates before using this OpenAI judge.")
    if any(type(n) is not int or n < 0 for n in (inputs, outputs)):
        raise ValueError("Invalid API usage")
    pin, pout = (Decimal(str(rate)) for rate in RATES[model])
    amount = (inputs * pin + outputs * pout) / (2 if batch else 1)
    return int(amount.to_integral_value(rounding=ROUND_CEILING))


def estimate(body: dict, *, batch: bool) -> int:
    # Overestimate text tokens with UTF-8 bytes plus room for chat/schema framing.
    inputs = len(json.dumps(body, ensure_ascii=False).encode()) + 1024
    if inputs > 100_000:
        raise SystemExit("Judge input exceeds the supported short-context pricing range.")
    return cost(body["model"], inputs, body["max_completion_tokens"], batch=batch)


@contextmanager
def ledger():
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(LEDGER, timeout=15)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS charges (
            id INTEGER PRIMARY KEY, micros INTEGER NOT NULL CHECK(micros >= 0),
            scope TEXT UNIQUE, request_ids TEXT, input_file TEXT, batch_id TEXT, settled INTEGER DEFAULT 0
        )""")
        yield db


def total(db) -> int:
    return db.execute("SELECT COALESCE(SUM(micros), 0) FROM charges").fetchone()[0]


def pending(scope: str):
    if not LEDGER.exists():
        return None
    with ledger() as db:
        return db.execute("SELECT * FROM charges WHERE scope = ?", (scope,)).fetchone()


def reserve(micros: int, scope=None, request_ids=None) -> int:
    """Commit before making the network call. Never replay an uncertain charge."""
    with ledger() as db:
        used = total(db)
        if used + micros > LIMIT:
            raise SystemExit(f"OpenAI budget exceeded: ${used/1e6:.6f} committed + "
                             f"${micros/1e6:.6f} requested exceeds ${LIMIT/1e6:.2f}.")
        if scope and db.execute("SELECT 1 FROM charges WHERE scope=?", (scope,)).fetchone():
            raise SystemExit("Another process reserved this batch. Re-run to check its status.")
        return db.execute("INSERT INTO charges(micros, scope, request_ids) VALUES (?,?,?)",
                          (micros, scope, json.dumps(request_ids))).lastrowid


def settle(charge: int, actual: int | None):
    # Without trustworthy usage keep the entire reservation against the limit.
    with ledger() as db:
        db.execute("""UPDATE charges SET micros=COALESCE(?,micros), settled=?, scope=NULL
                      WHERE id=?""", (actual, actual is not None, charge))


@contextmanager
def submitting(charge: int):
    """Only release a hold on a definitive rejection before inference."""
    try:
        yield
    except Exception as exc:
        if getattr(exc, "status_code", None) in (400, 401, 403, 404, 422, 429):
            settle(charge, 0)
        raise


def report():
    with ledger() as db:
        used = total(db)
        held = db.execute("SELECT COALESCE(SUM(micros),0) FROM charges WHERE settled=0").fetchone()[0]
    print(f"OpenAI judge: ${(used-held)/1e6:.6f} metered + ${held/1e6:.6f} reserved "
          f"of ${LIMIT/1e6:.2f} for this checkout.")
