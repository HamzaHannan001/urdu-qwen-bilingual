"""Measure Qwen2.5 tokenizer fertility on Urdu and project CPT token budgets.

Every token budget in the plan depends on how many Qwen tokens an Urdu word
costs. This script measures it on the A1 held-out test.txt (or any EOT-separated
file), optionally compares with the A1 BPE tokenizer, and estimates the Qwen
token count of the full A1 train.txt from its byte size.
"""
import argparse
import os
import sys
import time

from transformers import AutoTokenizer

from data_prep.common import BASE_MODEL, EOT, write_json
from data_prep.corpus_io import text_chunks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="EOT-separated Urdu text (A1 test.txt)")
    p.add_argument("--train-file", help="A1 train.txt, only its size is read, to project totals")
    p.add_argument("--a1-code-dir", help="A1 submission/Code dir, to compare with the A1 BPE tokenizer")
    p.add_argument("--a1-tokenizer", help="A1 Tokenizer/tokenizer.json")
    p.add_argument("--max-docs", type=int, default=0, help="0 = all documents")
    p.add_argument("--output", default="data/reports/fertility.json")
    a = p.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    a1 = None
    if a.a1_code_dir and a.a1_tokenizer:
        sys.path.insert(0, a.a1_code_dir)
        from bpe import BPETokenizer  # noqa: E402  (A1 implementation)
        a1 = BPETokenizer.load(a.a1_tokenizer)

    docs = []
    for i, chunk in enumerate(text_chunks(a.input)):
        text = chunk.replace(EOT, "").strip()
        if text:
            docs.append(text)
        if a.max_docs and len(docs) >= a.max_docs:
            break

    t0 = time.time()
    n_words = sum(len(d.split()) for d in docs)
    n_chars = sum(len(d) for d in docs)
    n_bytes = sum(len(d.encode("utf-8")) for d in docs)
    n_qwen = 0
    for i in range(0, len(docs), 256):
        n_qwen += sum(len(x) for x in tok(docs[i:i + 256], add_special_tokens=False)["input_ids"])
    result = {
        "input": os.path.basename(a.input), "documents": len(docs), "words": n_words,
        "chars": n_chars, "bytes": n_bytes,
        "qwen": {"tokens": n_qwen, "tokens_per_word": n_qwen / n_words,
                 "chars_per_token": n_chars / n_qwen, "bytes_per_token": n_bytes / n_qwen},
        "seconds": round(time.time() - t0, 1),
    }
    if a1:
        n_a1 = sum(len(a1.encode(d)) for d in docs)
        result["a1_bpe"] = {"tokens": n_a1, "tokens_per_word": n_a1 / n_words,
                            "bytes_per_token": n_bytes / n_a1}
    if a.train_file:
        train_bytes = os.path.getsize(a.train_file)
        est = train_bytes / result["qwen"]["bytes_per_token"]
        result["train_projection"] = {
            "train_bytes": train_bytes, "estimated_qwen_tokens": int(est),
            "budget_table": {f"{b}M_total_at_75pct_urdu": f"{min(1.0, b * 0.75e6 / est):.1%} of Urdu train"
                             for b in (25, 50, 100, 150, 200)},
        }
    write_json(a.output, result)
    q = result["qwen"]
    print(f"Qwen: {q['tokens_per_word']:.3f} tokens/word, {q['bytes_per_token']:.2f} bytes/token "
          f"on {len(docs):,} docs ({n_words:,} words)")
    if "a1_bpe" in result:
        print(f"A1 BPE: {result['a1_bpe']['tokens_per_word']:.3f} tokens/word")
    if "train_projection" in result:
        print(f"Estimated Qwen tokens in train.txt: {result['train_projection']['estimated_qwen_tokens']:,}")


if __name__ == "__main__":
    main()
