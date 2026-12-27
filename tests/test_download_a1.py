"""Offline tests of the Assignment 1 download and Stage 1 handoff."""
import hashlib
from email.message import Message
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import run
from data_prep import download_a1


def response(body, content_type="application/octet-stream"):
    stream = BytesIO(body)
    stream.headers = Message()
    stream.headers["Content-Type"] = content_type
    return stream


@pytest.fixture
def source(monkeypatch):
    body = b"document<|endoftext|>"
    splits = tuple(download_a1.Split(name + ".txt", name, len(body), hashlib.sha256(body).hexdigest())
                   for name in ("train", "val", "test"))
    monkeypatch.setattr(download_a1, "SPLITS", splits)
    request = Mock(side_effect=lambda *args, **kwargs: response(body))
    monkeypatch.setattr(download_a1, "urlopen", request)
    return request


def test_download_and_stage1_use_same_directory(tmp_path, monkeypatch, source):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "REPO", str(tmp_path))
    monkeypatch.setattr(run.sys, "argv", ["run.py", "download-a1-corpus"])
    run.main()
    run.main()
    assert source.call_count == 3
    directory = tmp_path / "work/train_data"
    assert {p.name for p in directory.iterdir()} == {"train.txt", "val.txt", "test.txt"}
    args = SimpleNamespace(root=tmp_path / "work", a1=None)
    assert run.Pipeline(args).a1_dir() == directory


def test_dry_run_no_network_or_files(tmp_path, source):
    download_a1.download_corpus(tmp_path / "missing", dry_run=True)
    source.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_existing_bad_file_preserved(tmp_path, source):
    path = tmp_path / "train.txt"
    path.write_bytes(b"local copy")
    with pytest.raises(SystemExit, match="Preserved"):
        download_a1.download_corpus(tmp_path)
    source.assert_not_called()
    assert path.read_bytes() == b"local copy"


@pytest.mark.parametrize("bad", [b"short", b"x" * len(b"document<|endoftext|>"), b"x" * 100, b"<html>"])
def test_bad_download_never_published(tmp_path, source, bad):
    mime = "text/html" if bad.startswith(b"<") else "text/plain"
    source.side_effect = [response(bad, mime)]
    with pytest.raises(SystemExit, match="Could not download"):
        download_a1.download_corpus(tmp_path)
    assert not list(tmp_path.iterdir())


def test_retry_skips_verified_splits(tmp_path, source):
    body = b"document<|endoftext|>"
    source.side_effect = [response(body), TimeoutError(), response(body), response(body)]
    with pytest.raises(SystemExit, match="val.txt"):
        download_a1.download_corpus(tmp_path)
    assert list(tmp_path.iterdir()) == [tmp_path / "train.txt"]
    download_a1.download_corpus(tmp_path)
    assert source.call_count == 4
