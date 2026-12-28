"""Recount blinded Urdu follow-up decisions from saved answers, without inference."""
import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path

from artifacts import file_digest
from data_prep.common import read_jsonl


def paired(before: set[str], after: set[str]) -> dict:
    """Two-sided exact McNemar test on paired binary outcomes."""
    gained, lost = len(after - before), len(before - after)
    n = gained + lost
    tail = sum(comb(n, i) for i in range(min(gained, lost) + 1))
    return {"gained": gained, "lost": lost, "p": min(1.0, 2 * tail / 2**n)}


def recount(folder: Path, prompts: Path, models: tuple[str, ...], tag: str = "") -> dict:
    """The selection study used numeric model IDs. The later study prefixed question IDs."""
    key = json.loads((folder / ("key.json" if tag else "mapping.json")).read_text())
    grades = json.loads((folder / "passes.json").read_text())
    questions = list(read_jsonl(prompts))
    ids = {q["id"] for q in questions}
    prefix = tag[:1]
    if len(ids) != len(questions) or {prefix + i for i in ids} != {k for k in key if k.startswith(prefix)}:
        raise ValueError("Missing or duplicate question IDs")
    for item, letters in grades.items():
        if item not in key or not set(letters) <= key[item].keys():
            raise ValueError(f"Unknown decision for {item}")

    report = {}
    passes = {}
    for model in models:
        stem = f"{model}-{tag}" if tag else f"fresh-{model}"
        answers = folder / f"{stem}.answers"
        meta = json.loads((folder / f"{stem}.meta.json").read_text())
        if (file_digest(answers) != meta["output" if tag else "output_sha"]
                or file_digest(prompts) != meta["prompt" if tag else "prompt_sha"]):
            raise ValueError(f"Digest mismatch for {stem}")
        passed = {"ur": set(), "en": set()}
        tasks = {"ur": Counter(), "en": Counter()}
        cutoffs = loops = 0
        for q, row in zip(questions, read_jsonl(answers), strict=True):
            if row["model"] != model or any(row[k] != v for k, v in q.items()):
                raise ValueError(f"Unexpected model or question in {stem}")
            item = prefix + q["id"]
            cutoffs += row["hit_max"]
            loops += row["loop"]
            options = [letter for letter, group in key[item].items() if model in map(str, group)]
            eligible = bool(row["response"].strip()) and not row["hit_max"]
            if len(options) != int(eligible):
                raise ValueError(f"Invalid blind mapping for {item} in {stem}")
            if eligible and options[0] in grades.get(item, ""):
                lang = q["expected_lang"]
                passed[lang].add(q["id"])
                tasks[lang][q["task"]] += 1
        passes[model] = passed
        report[model] = {"passed": {k: len(v) for k, v in passed.items()},
                         "by_task": tasks, "cutoffs": cutoffs, "loops": loops}
    if tag:
        report["paired"] = {k: paired(passes["base"][k], passes["final"][k]) for k in ("ur", "en")}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work"))
    root = parser.parse_args().work
    selection = root / "sft10517/comparison"
    followup = root / "urdu5000"
    prior = selection / "fresh.jsonl"
    results = {
        "selection": recount(selection, prior, ("75", "100", "125", "150", "165")),
        "prior": recount(followup, prior, ("base", "mid", "final"), "prior"),
        "fresh": recount(followup, followup / "fresh.jsonl", ("base", "final"), "fresh"),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
