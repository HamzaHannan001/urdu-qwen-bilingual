"""Bounded-memory reads that never cut through a pre-tokenization boundary."""
EOT = "<|endoftext|>"


def text_chunks(path):
    """Yield chunks ending at EOT, retaining every newline and character."""
    pending = ""
    with open(path, encoding="utf-8", newline="") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            pending += block
            parts = pending.split(EOT)
            pending = parts.pop()
            for part in parts:
                yield part + EOT
        if pending:
            yield pending
