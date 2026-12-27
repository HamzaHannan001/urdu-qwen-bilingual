"""Explicit Urdu corpus normalization; never called by BPETokenizer."""
import re
import unicodedata

TRANSLATION = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ـ": None,
    **{chr(0x660 + i): str(i) for i in range(10)},
    **{chr(0x6F0 + i): str(i) for i in range(10)},
})


def normalize(text: str) -> str:
    """Use NFC, fold Arabic letter variants/digits, preserve marks and ZWNJ.

    ZWNJ has a meaningful joining function in Urdu and is kept. Other format
    controls (including ZWJ, BOM and bidi marks) are removed. Gol heh and
    do-chashmi heh remain different. NFC avoids compatibility-folding symbols.
    """
    text = unicodedata.normalize("NFC", text).translate(TRANSLATION)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(c for c in text if c == "\u200c" or
                   unicodedata.category(c) not in {"Cf", "Cc"} or c in "\n\t")
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
