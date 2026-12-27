"""Create a small A1-format corpus (train/val/test.txt) for smoke-testing Stage 1.

Uses XL-Sum Urdu articles and injects known near-duplicates so the dedup and
leak counters can be checked:  N_DUP train->train copies and N_LEAK test->train
copies, each with a few words changed.
"""
import argparse
import os
import random
from itertools import islice

from data_prep import sources
from data_prep.common import EOT
from data_prep.normalize import normalize

N_DUP, N_LEAK = 20, 10


def perturb(text, rng, k=3):
    w = text.split()
    for _ in range(k):
        w[rng.randrange(len(w))] = "تبدیل"
    return " ".join(w)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--train", type=int, default=2000)
    a = p.parse_args()
    rng = random.Random(0)
    articles = (r for r in sources.xlsum("urdu", "train") if 150 <= len(r["text"].split()) <= 600)
    docs = [normalize(r["title"] + "\n" + r["text"]) for r in islice(articles, a.train + 200)]
    test, val, train = docs[:100], docs[100:200], docs[200:]
    train += [perturb(rng.choice(train), rng) for _ in range(N_DUP)]
    train += [perturb(test[i], rng) for i in range(N_LEAK)]
    rng.shuffle(train)
    os.makedirs(a.out, exist_ok=True)
    for name, split in (("train", train), ("val", val), ("test", test)):
        with open(os.path.join(a.out, f"{name}.txt"), "w", encoding="utf-8", newline="") as f:
            for d in split:
                f.write(d + EOT + "\n")
    print({k: len(v) for k, v in (("train", train), ("val", val), ("test", test))})


if __name__ == "__main__":
    main()
