"""Word n-gram decontamination against evaluation text (default n = 13).

An index is built from evaluation prompts and references (and optionally the
A1 held-out test documents). A training document is contaminated when it shares
at least one n-gram with that index. Hashes use Python's per-process `hash`, so
the index lives in memory and is rebuilt each run (cheap: eval text is small).
"""
from data_prep.common import read_jsonl, words


def ngrams(text, n=13):
    toks = words(text)
    return (" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1))


class NgramIndex:
    def __init__(self, n=13):
        self.n = n
        self.hashes = set()

    def add(self, text):
        self.hashes.update(hash(g) for g in ngrams(text, self.n))

    def contaminated(self, text) -> bool:
        if not self.hashes:
            return False
        return any(hash(g) in self.hashes for g in ngrams(text, self.n))

    def __len__(self):
        return len(self.hashes)

    @classmethod
    def from_eval_prompts(cls, path, n=13):
        """Index every prompt and reference in eval/prompts.jsonl."""
        idx = cls(n)
        for row in read_jsonl(path):
            idx.add(row.get("prompt", ""))
            idx.add(row.get("reference", "") or "")
            idx.add(row.get("source_text", "") or "")
        return idx

    def add_text_file(self, path):
        """Index a corpus file whose documents are separated by <|endoftext|>."""
        from data_prep.corpus_io import text_chunks
        from data_prep.common import EOT
        for chunk in text_chunks(path):
            self.add(chunk.replace(EOT, " "))
        return self
