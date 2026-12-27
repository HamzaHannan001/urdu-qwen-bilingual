"""Loaders for external datasets that are not plain `load_dataset` calls.

XL-Sum and Bactrian-X still ship as loading scripts, which current `datasets`
releases refuse to run, so their raw files are downloaded from the Hub instead.
"""
import gzip
import io
import json
import re
import tarfile


def xlsum(language: str, split: str):
    """Yield XL-Sum records {id, url, title, summary, text}. language: 'urdu' | 'english'.

    split: 'train' | 'val' | 'test'.
    """
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("csebuetnlp/xlsum", f"data/{language}_XLSum_v2.0.tar.bz2",
                           repo_type="dataset")
    with tarfile.open(path, "r:bz2") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith(f"_{split}.jsonl"):
                for line in io.TextIOWrapper(tar.extractfile(member), encoding="utf-8"):
                    if line.strip():
                        yield json.loads(line)
                return
    raise FileNotFoundError(f"No *_{split}.jsonl in XL-Sum {language}")


def bactrian(lang_code: str = "ur"):
    """Yield Bactrian-X records {instruction, input, output, id}."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("MBZUAI/Bactrian-X", f"data/{lang_code}.json.gz", repo_type="dataset")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            yield from json.load(f)
        else:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def flores_pairs(split: str = "devtest"):
    """Yield aligned (id, urdu, english) sentences from FLORES+ (gated: needs HF token
    and accepted terms on https://huggingface.co/datasets/openlanguagedata/flores_plus)."""
    from datasets import load_dataset
    ur = load_dataset("openlanguagedata/flores_plus", "urd_Arab", split=split)
    en = load_dataset("openlanguagedata/flores_plus", "eng_Latn", split=split)
    en_by_id = {r["id"]: r["text"] for r in en}
    for r in ur:
        if r["id"] in en_by_id:
            yield r["id"], r["text"], en_by_id[r["id"]]


# OPUS-100 en-ur is dominated by Quran translations (Tanzil): >55% of length-filtered
# pairs match this pattern and much of the rest is scripture without keywords.
RELIGIOUS = re.compile(
    r"\b(Allah|God|Lord|Prophet|Messenger|Hereafter|believers?|disbeliev\w*|unbeliev\w*|verily|"
    r"We (?:have|had|sent|gave|shall|created)|Our (?:signs|revelations|verses)|Resurrection|Paradise|"
    r"Hell|apostles?|Moses|Pharaoh|Firaun|infidels?|idolaters?|worship|ye|thee|thou|torment|punishment)\b",
    re.I)


def opus_pairs(split: str = "test"):
    """Fallback parallel data: OPUS-100 en-ur, scripture-like pairs removed (still noisy)."""
    from datasets import load_dataset
    ds = load_dataset("Helsinki-NLP/opus-100", "en-ur", split=split, streaming=True)
    for i, r in enumerate(ds):
        en = r["translation"]["en"]
        if not RELIGIOUS.search(en):
            yield f"opus-{split}-{i}", r["translation"]["ur"], en
