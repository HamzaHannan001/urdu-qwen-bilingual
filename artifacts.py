"""Local file identity shared by preprocessing, training and evaluation."""
import hashlib
from pathlib import Path


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_files(path: str | Path) -> dict[str, str]:
    """Fingerprint local weights and tokenizer files. Hub models use their supplied ID."""
    folder = Path(path)
    if not folder.is_dir():
        return {}
    suffixes = {".json", ".safetensors", ".bin", ".txt", ".jinja"}
    return {p.name: file_digest(p) for p in sorted(folder.iterdir()) if p.is_file() and p.suffix in suffixes}
