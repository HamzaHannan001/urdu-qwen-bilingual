"""Index word n-grams in one process. Python string hashes differ between spawned workers."""
from pathlib import Path

from data_prep.common import EOT, clean_text, words
from data_prep.corpus_io import text_chunks
from data_prep.prompts import load_prompts, translation_source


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
    def from_eval_prompts(cls, path: str | Path, n: int = 13, *, smoke: bool = False):
        return cls._from_rows(load_prompts(path, smoke=smoke), n)

    @classmethod
    def _from_rows(cls, rows: list[dict[str, str]], n: int):
        idx = cls(n)
        for row in rows:
            idx.add(row["prompt"])
            idx.add(row["reference"])
            idx.add(row.get("source_text", ""))
        return idx

    def add_text_file(self, path: str | Path):
        """Protect each A1 test document without indexing cross-document sequences."""
        for chunk in text_chunks(path):
            self.add(clean_text(chunk.replace(EOT, " "), "ur"))
        return self

    @classmethod
    def for_cpt(cls, path: str | Path, a1_test: str | Path, *, smoke: bool = False):
        """Screen both CPT pools against all held-out text, including unsampled examples."""
        from data_prep import sources
        rows = load_prompts(path, smoke=smoke)
        idx = cls._from_rows(rows, 13).add_text_file(a1_test)
        if smoke:
            return idx
        for language, lang in (("urdu", "ur"), ("english", "en")):
            for item in sources.xlsum(language, "test"):
                idx.add(clean_text(item["text"], lang))
                idx.add(clean_text(item["summary"], lang))
        pairs = sources.flores_pairs("devtest") if translation_source(rows) == "flores" else sources.opus_pairs("test")
        for _, ur, en in pairs:
            idx.add(clean_text(ur, "ur"))
            idx.add(clean_text(en, "en"))
        return idx
