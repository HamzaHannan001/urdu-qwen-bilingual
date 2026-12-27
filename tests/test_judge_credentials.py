"""Exercise local credentials without using the developer's keys or making requests."""
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from eval import credentials, judge


def test_example_contains_only_blank_judge_keys():
    example = Path(__file__).resolve().parents[1] / ".env.example"
    lines = example.read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if line and not line.startswith("#")] == [
        f"{name}=" for name in credentials.KEY_NAMES.values()
    ]


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    monkeypatch.setattr(credentials, "ENV_FILE", path)
    for name in credentials.KEY_NAMES.values():
        monkeypatch.delenv(name, raising=False)
    return path


def test_checkout_only_and_shell_precedence(env_file, tmp_path, monkeypatch):
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    (child / ".env").write_text("GEMINI_API_KEY=wrong-folder\n")
    assert credentials.judge_keys() == {}
    env_file.write_text(
        "# selected providers\nexport OPENAI_API_KEY = 'local=value' # comment\n"
        'GROQ_API_KEY="groq-test"\nGEMINI_API_KEY=\nANTHROPIC_API_KEY=disabled\n'
        "OTHER_SETTING=ignored\n"
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    assert list(credentials.judge_keys()) == ["groq", "openai"]
    assert credentials.judge_keys()["openai"] == "local=value"
    monkeypatch.setenv("OPENAI_API_KEY", "shell-value")
    assert credentials.judge_keys()["openai"] == "shell-value"
    assert "GROQ_API_KEY" not in os.environ


@pytest.mark.parametrize("provider", credentials.KEY_NAMES)
def test_direct_judge_passes_local_key_only_to_client(env_file, monkeypatch, provider):
    name = credentials.KEY_NAMES[provider]
    env_file.write_text(f"{name}=dummy-key\n")
    client = Mock()
    if provider == "anthropic":
        monkeypatch.setattr("anthropic.Anthropic", client)
        judge.AnthropicJudge("model", "medium")
    else:
        monkeypatch.setattr("openai.OpenAI", client)
        judge.OpenAIJudge("model", provider)
    assert client.call_args.kwargs["api_key"] == "dummy-key"
    assert name not in os.environ


def test_malformed_key_is_redacted_and_mock_ignores_file(env_file, monkeypatch, tmp_path):
    env_file.write_text("OPENAI_API_KEY='sensitive-value\n")
    with pytest.raises(SystemExit, match="line 1") as error:
        credentials.judge_keys()
    assert "sensitive-value" not in str(error.value)
    monkeypatch.setattr("sys.argv", ["judge", "pointwise", "--backend", "mock", "--out", str(tmp_path)])
    monkeypatch.setattr(judge, "pointwise", Mock())
    judge.main()
