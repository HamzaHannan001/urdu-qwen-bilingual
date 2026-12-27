"""Shared constants, I/O helpers and text filters for Stage 1.

The filters are carried over from Assignment 1 (`clean_corpus.py`) so that the
SFT data and English replay are screened with the same rules as the CPT corpus.
"""
import gzip
import json
import re
from pathlib import Path

import regex

from data_prep.normalize import normalize

EOT = "<|endoftext|>"
BASE_MODEL = "Qwen/Qwen2.5-0.5B"

# One system prompt for SFT data, evaluation and the demo.
SYSTEM_PROMPT = (
    "You are a helpful bilingual assistant. Always reply in the language of the "
    "user's request: Urdu for Urdu, English for English. "
    "آپ ایک مددگار دو لسانی معاون ہیں۔ اردو سوال کا جواب اردو میں اور انگریزی سوال کا جواب انگریزی میں دیں۔"
)

# --- Assignment 1 filters --------------------------------------------------
ARABIC = regex.compile(r"\p{Script=Arabic}")
LATIN = regex.compile(r"\p{Script=Latin}")
LETTERS = regex.compile(r"\p{L}")
URDU_HINT = regex.compile(
    r"(?<![\p{L}\p{M}])(?:ہے|ہیں|تھا|تھی|تھے|اور|کے|کی|کا|کو|میں|سے|نے|پر|یہ|وہ|ایک|لیے|نہیں|کر|بھی)(?![\p{L}\p{M}])")
CONTACT = re.compile(
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b\d{5}-\d{7}-\d\b|(?:\+92|0092|\b03\d{2})[\s-]?\d{7,10}")
BROKEN = re.compile("[�\ud800-\udfff]")  # replacement char / lone surrogates
WORD = regex.compile(r"[\p{L}\p{M}\p{N}‌]+")


def script_ratio(text: str, script=ARABIC) -> float:
    """Share of letters belonging to `script` (0.0 when there are no letters)."""
    letters = LETTERS.findall(text)
    if not letters:
        return 0.0
    return len(script.findall("".join(letters))) / len(letters)


def detect_lang(text: str) -> str:
    """Coarse Urdu/English/other decision used for language-consistency checks."""
    ar, la = script_ratio(text, ARABIC), script_ratio(text, LATIN)
    if ar >= 0.65:
        return "ur"
    if la >= 0.8:
        return "en"
    return "mixed"


def matches_lang(text: str, lang: str, role: str = "answer") -> bool:
    """General language check for evaluation and SFT prompts.

    Urdu answers may embed English names/terms (e.g. "آشر (Usher)"), so >= 50% Arabic-script
    letters is enough. Urdu prompts may quote English text to translate or discuss, so
    >= 30% suffices. English text must be essentially free of Arabic script.
    """
    ar = script_ratio(text, ARABIC)
    if lang == "ur":
        return ar >= (0.5 if role == "answer" else 0.3)
    return ar <= (0.05 if role == "answer" else 0.2) and script_ratio(text, LATIN) >= 0.7


def matches_sft_answer(text: str, lang: str) -> bool:
    """Use the plan's stricter Urdu script threshold when selecting training answers."""
    return script_ratio(text) >= 0.65 if lang == "ur" else matches_lang(text, lang)


def is_urdu(text: str) -> bool:
    """Arabic-script ratio plus Urdu function words (separates Urdu from Arabic/Persian)."""
    if script_ratio(text) < 0.65:
        return False
    return len(text.split()) < 25 or len(URDU_HINT.findall(text)) >= 2


def has_contact(text: str) -> bool:
    return bool(CONTACT.search(text))


def is_broken(text: str) -> bool:
    return bool(BROKEN.search(text))


def repetitive(text: str, min_words: int = 50, min_unique_ratio: float = 0.3) -> bool:
    words = text.split()
    return len(words) >= min_words and len(set(words)) / len(words) < min_unique_ratio


def clean_text(text: str, lang: str) -> str:
    """Urdu: the A1 normalizer. English: NFC + trim only (keeps code indentation)."""
    if lang == "ur" or ARABIC.search(text):
        return normalize(text)
    import unicodedata
    return unicodedata.normalize("NFC", text).replace("\r\n", "\n").strip()


def words(text: str) -> list:
    return WORD.findall(text.lower())


# --- JSONL helpers ----------------------------------------------------------
def open_text(path, mode="rt"):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, mode, encoding="utf-8", compresslevel=3) if "w" in mode \
            else gzip.open(path, mode, encoding="utf-8")
    return open(path, mode.replace("t", ""), encoding="utf-8")


def read_jsonl(path):
    with open_text(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open_text(path, "wt") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
