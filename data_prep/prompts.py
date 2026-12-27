"""Validate the frozen benchmark before using it. Also imported by the stdlib-only runner."""
import json
from collections import Counter
from pathlib import Path


def translation_source(rows: list[dict[str, str]]) -> str:
    sources = {r["source"].partition(":")[0] for r in rows if r["task"] == "translation"}
    if sources not in ({"flores"}, {"opus"}):
        raise ValueError("Expected a single translation source (flores or opus)")
    return sources.pop()


def validate_prompts(rows: list[dict[str, str]], *, smoke: bool = False, per_cell: int = 10) -> None:
    expected = {(task, lang): 10 if task == "qa" else per_cell
                for task in ("qa", "translation", "summarization") for lang in ("ur", "en")}
    if smoke:
        del expected["summarization", "en"]
    counts = Counter()
    seen = set()
    for line, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Expected a prompt object at row {line}")
        fields = ["id", "task", "prompt", "reference", "source", "prompt_lang", "expected_lang"]
        if row.get("task") != "qa":
            fields.append("source_text")
        for field in fields:
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Missing or invalid {field} at prompt row {line}")
        if row["id"] in seen or row["prompt_lang"] != row["expected_lang"]:
            raise ValueError(f"Duplicate ID or inconsistent answer language at prompt row {line}")
        seen.add(row["id"])
        counts[row["task"], row["expected_lang"]] += 1
    if per_cell <= 0 or counts != expected:
        raise ValueError(f"Expected {expected} evaluation prompts by task and language, found {dict(counts)}")
    translation_source(rows)


def load_prompts(path: str | Path, *, smoke: bool = False) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    validate_prompts(rows, smoke=smoke)
    return rows
