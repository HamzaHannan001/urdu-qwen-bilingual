"""Fetch the original Assignment 1 text splits and verify pinned Drive metadata."""
import os
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from artifacts import file_digest


@dataclass(frozen=True)
class Split:
    name: str
    drive_id: str
    size: int
    sha256: str


# Original train_data folder linked in docs/PROJECT_PLAN.md. Only the text files
# are used by the Qwen pipeline. Sizes and SHA-256 values come from Drive.
SPLITS = (
    Split("test.txt", "1smrUF1VO1yryOeD28yYKcyojiF4UZOJR", 6_888_824,
          "98ffa9539f67171ad90d7b453567c311bd7f050c5c040587d3f0fcfb5891e2f3"),
    Split("val.txt", "1djfySeSFnMdotI2X5TAvJsn0XYvMe_5v", 5_881_131,
          "58fda8a3c13cd7ccb8cdc3a61f1d6ccd33d6ae9022e5627bfea5c826d0204b75"),
    Split("train.txt", "1wQCCyzjD03-ItCryIkz75nju3ESHiLDS", 646_119_920,
          "7182ea0d13a77f16c34e0e05e0cb8e854282cb56439208dec82bc86602f571f9"),
)


def verify(path: Path, split: Split) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file at {path}")
    if path.stat().st_size != split.size or file_digest(path) != split.sha256:
        raise ValueError(f"{split.name} does not match the expected size and SHA-256 from Drive")


def fetch(split: Split, dest: Path) -> None:
    url = f"https://drive.usercontent.google.com/download?id={split.drive_id}&export=download&confirm=t"
    # Keep unverified data off the final path, including on interruption.
    with TemporaryDirectory(dir=dest, prefix=".a1-") as scratch:
        temp = Path(scratch, split.name)
        with urlopen(url, timeout=90) as response, temp.open("xb") as output:
            if response.headers.get_content_type() == "text/html":
                raise ValueError("Drive returned an access or confirmation page. Check the shared link.")
            while block := response.read(1024 * 1024):
                if output.tell() + len(block) > split.size:
                    raise ValueError(f"Drive returned more bytes than expected for {split.name}")
                output.write(block)
        verify(temp, split)
        # Publish atomically without replacing a file created by another process.
        os.link(temp, dest / split.name)


def download_corpus(dest: Path, *, dry_run: bool = False) -> None:
    if dry_run:
        for split in SPLITS:
            print(f"Would verify or download {dest / split.name} ({split.size:,} bytes)")
        return

    dest.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        path = dest / split.name
        if path.exists() or path.is_symlink():
            try:
                verify(path, split)
            except ValueError as exc:
                raise SystemExit(f"{exc}. Preserved {path}. Move it aside or choose a fresh --a1 folder.") from exc
            print(f"Verified existing {path}")
            continue

        print(f"Downloading {split.name} ({split.size:,} bytes)", flush=True)
        try:
            fetch(split, dest)
        except (OSError, HTTPException, ValueError) as exc:
            raise SystemExit(f"Could not download {split.name}: {exc}. Rerun download-a1-corpus to retry.") from exc
        print(f"Verified {path}")
