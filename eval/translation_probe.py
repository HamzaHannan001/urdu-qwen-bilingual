"""Replay the local Urdu translation diagnostic. Print aggregate metrics only."""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from artifacts import file_digest
from data_prep.common import clean_text, read_jsonl, words


def rephrase(prompt: str) -> str:
    """Use the training instruction with the English sentence from a frozen prompt."""
    sentence = re.search(r"[A-Za-z].*", prompt)
    if not sentence:
        raise ValueError("Expected an English source sentence")
    return "اردو میں ترجمہ کریں۔\n" + sentence[0]


def word_forms(prompt: str) -> list[str]:
    return re.findall("[a-z]+", prompt.lower())


def main():
    from sacrebleu.metrics import CHRF

    from eval.generate import generate_all
    from eval.models import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work/urdu5000"))
    root = parser.parse_args().root
    model_dir = root / "runs/urdu5000/final"
    train = root / "data/sft/train.jsonl"
    fresh = root / "fresh.jsonl"
    meta = json.loads((root / "final-fresh.meta.json").read_text())
    mix = json.loads((root / "mix.json").read_text())
    for path, digest in [(train, mix["train_hash"]), (fresh, meta["prompt"]),
                         (model_dir / "model.safetensors", meta["weights"])]:
        if file_digest(path) != digest:
            raise ValueError(f"Unexpected input digest for {path}")

    pairs = [(r["messages"][1]["content"], r["messages"][2]["content"])
             for r in read_jsonl(train) if r["source"] == "tatoeba_ur"]
    held_out = [(rephrase(r["prompt"]), r["reference"]) for r in read_jsonl(fresh)
                if r["task"] == "translation" and r["expected_lang"] == "ur"]
    vocab = Counter(w for prompt, _ in pairs for w in word_forms(prompt))
    missing = sum(bool(set(word_forms(q)) - vocab.keys()) for q, _ in held_out)
    print("English forms", len(vocab), "singletons", sum(n == 1 for n in vocab.values()),
          "held-out sentences with unseen forms", missing)

    model, tokenizer = load(str(model_dir), padding_side="left")
    for label, examples in [("seen", random.Random(920417).sample(pairs, 64)), ("rephrased", held_out)]:
        inputs = [{"prompt": q} for q, _ in examples]
        answers = generate_all(model, tokenizer, inputs, "chat", 160, 8, 1.1)
        responses = [a["response"] for a in answers]
        refs = [ref for _, ref in examples]
        exact = overlap = 0
        for response, ref in zip(responses, refs, strict=True):
            predicted = words(clean_text(response, "ur"))
            expected = words(clean_text(ref, "ur"))
            exact += predicted == expected
            overlap += bool(set(predicted) & set(expected))
        score = CHRF(word_order=2).corpus_score(responses, [refs]).score
        print(label, len(examples), "exact", exact, "overlap", overlap,
              "chrF++", round(score, 2), "cutoffs", sum(a["hit_max"] for a in answers))


if __name__ == "__main__":
    main()
