"""Read only judge credentials, without exporting them to other pipeline stages."""
import os
import shlex
from collections.abc import Mapping
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
# Stage 4 selects the provider explicitly, even if multiple keys are present.
KEY_NAMES = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def judge_keys(environ: Mapping[str, str] = os.environ) -> dict[str, str]:
    """Resolve single-line assignments. An explicit shell value wins, even if empty."""
    values: dict[str, str] = {}
    if ENV_FILE.is_file():
        for number, line in enumerate(ENV_FILE.read_text(encoding="utf-8-sig").splitlines(), 1):
            name, sep, raw = line.strip().removeprefix("export ").partition("=")
            name = name.strip()
            if name not in KEY_NAMES.values() or name in environ:
                continue
            try:
                parts = shlex.split(raw, comments=True)
            except ValueError:
                raise SystemExit(f"Invalid quoting in .env line {number} ({name})") from None
            if not sep or len(parts) > 1:
                raise SystemExit(f"Expected a single {name} value in .env line {number}")
            values[name] = parts[0] if parts else ""
    keys = {backend: environ.get(name, values.get(name, "")).strip() for backend, name in KEY_NAMES.items()}
    return {backend: value for backend, value in keys.items() if value}
