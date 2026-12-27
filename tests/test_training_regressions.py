"""Offline training checks. No model downloads or accelerators required."""
import json
from types import SimpleNamespace

import pytest

from train.cpt_mlx import batch_slices, checkpoint_due
from train.run_state import prepare_run


def test_throughput_excludes_only_evaluations_during_training(monkeypatch):
    from train import cpt

    clock = iter([0, 5, 5, 9, 11, 17])
    monkeypatch.setattr(cpt, "time", SimpleNamespace(time=lambda: next(clock)))
    timer = cpt.Throughput(1000)
    state = SimpleNamespace(global_step=0, max_steps=2, log_history=[])
    timer.on_prediction_step(None, state, None)
    timer.on_evaluate(None, state, None)
    timer.on_train_begin(None, state, None)
    timer.on_prediction_step(None, state, None)
    timer.on_evaluate(None, state, None)
    state.global_step = 1
    logs = {"loss": 2.5}
    timer.on_log(None, state, None, logs)
    assert logs["train_tokens_per_sec"] == 100  # 12 elapsed seconds, 2 in validation


def test_mlx_checkpoint_at_retained_final_step():
    saved = [step for step in range(1, 7) if checkpoint_due(step, 6, 3, keep_final=True)]
    assert saved == [3, 6]
    assert checkpoint_due(8, 8, 3, keep_final=True)
    assert not checkpoint_due(6, 6, 3, keep_final=False)


def test_mlx_partial_step_weights_each_block_equally():
    # Three remaining blocks in a nominal four-block step. Last microbatch has one.
    slices = list(batch_slices(3, 2))
    assert slices == [(slice(0, 2), 2 / 3), (slice(2, 3), 1 / 3)]
    assert list(batch_slices(4, 2)) == [(slice(0, 2), 0.5), (slice(2, 4), 0.5)]


@pytest.fixture
def run(tmp_path):
    data = tmp_path / "mixture"
    data.mkdir()
    (data / "data-00000-of-00001.arrow").write_bytes(b"abcd")
    cfg = dict(model_name_or_path="org/model", train_dir="mixture", method="full",
               learning_rate=1e-4, tokens_per_step=4096, max_steps=6)
    out = tmp_path / "run"
    assert prepare_run(out, cfg, tmp_path, stage="cpt", engine="torch")
    return out, cfg


def test_verified_finished_run_and_stale_data(run, tmp_path):
    out, cfg = run
    final = out / "final"
    final.mkdir()
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        (final / name).write_text("{}")
    (out / "cpt_summary.json").write_text(json.dumps({"train_runtime_hours": 0.01}))
    (out / "trainer_state.json").write_text(json.dumps({"global_step": 6}))
    assert not prepare_run(out, cfg, tmp_path, stage="cpt", engine="torch")
    with pytest.raises(SystemExit, match="max_steps"):
        prepare_run(out, {**cfg, "max_steps": 8}, tmp_path, stage="cpt", engine="torch")
    (tmp_path / "mixture/data-00000-of-00001.arrow").write_bytes(b"dcba")
    with pytest.raises(SystemExit, match="data"):
        prepare_run(out, cfg, tmp_path, stage="cpt", engine="torch")


def test_reject_changed_checkpoint_but_allow_extension(run, tmp_path):
    out, cfg = run
    (out / "checkpoint-6").mkdir()
    for key, value in (("method", "lora"), ("tokens_per_step", 2048), ("max_steps", 4),
                       ("learning_rate", 0.1), ("model_name_or_path", "another/model")):
        with pytest.raises(SystemExit, match=key):
            prepare_run(out, {**cfg, key: value}, tmp_path, stage="cpt", engine="torch")
    with pytest.raises(SystemExit, match="engine"):
        prepare_run(out, cfg, tmp_path, stage="cpt", engine="mlx")
    assert prepare_run(out, {**cfg, "max_steps": 8}, tmp_path, stage="cpt", engine="torch")


def test_partial_or_legacy_output_never_skipped(run, tmp_path):
    out, cfg = run
    (out / "final").mkdir()
    (out / "final/config.json").write_text("{}")
    with pytest.raises(SystemExit, match="incomplete"):
        prepare_run(out, cfg, tmp_path, stage="cpt", engine="torch")
    (out / "run_inputs.json").unlink()
    with pytest.raises(SystemExit, match="run_inputs.json"):
        prepare_run(out, cfg, tmp_path, stage="cpt", engine="torch")


def test_sft_changed_weights_or_split(tmp_path):
    src = tmp_path / "model"
    src.mkdir()
    weights = src / "model.safetensors"
    weights.write_bytes(b"model")
    for split in ("train", "val"):
        (tmp_path / f"{split}.jsonl").write_text("{}")
    cfg = dict(model_name_or_path=str(src), sft_dir=".")
    out = tmp_path / "run"
    assert prepare_run(out, cfg, tmp_path, stage="sft", engine="torch")
    (out / "checkpoint-1").mkdir()
    weights.write_bytes(b"other")
    with pytest.raises(SystemExit, match="model"):
        prepare_run(out, cfg, tmp_path, stage="sft", engine="torch")
    weights.write_bytes(b"model")
    (tmp_path / "val.jsonl").write_text('{"x": 1}')
    with pytest.raises(SystemExit, match="data"):
        prepare_run(out, cfg, tmp_path, stage="sft", engine="torch")


@pytest.mark.parametrize("override", [{"name": "Other chip"}, {"memory_gb": 16}])
def test_profile_from_other_hardware_is_ignored(tmp_path, monkeypatch, override):
    from train import device

    host = {"kind": "mps", "name": "Sample chip", "memory_gb": 32}
    monkeypatch.setattr(device, "describe", lambda: host)
    monkeypatch.setattr(device, "kind", lambda: "mps")
    profile = {"device": {**host, **override}, "cpt": {"per_device_batch_size": 7}}
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    assert device.load_profile(path) == {}
    cfg, sources = device.resolve({}, "cpt", profile)
    assert sources["per_device_batch_size"] == "default" and cfg["per_device_batch_size"] == 4
