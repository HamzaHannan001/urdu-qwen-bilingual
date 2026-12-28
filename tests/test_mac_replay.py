"""Small fixtures for the partial SFT schedule, publication metadata and replay commands."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import run
from train import push_model
from train.config import load_config
from train.run_state import prepare_run


def test_replay_keeps_both_arms_on_one_schedule(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", ["run.py", "stage3", "--root", str(tmp_path),
                                     "--replay-mac", "--budget", "balanced", "--dry-run"])
    run.main()
    commands = capsys.readouterr().out
    assert commands.count("configs/sft_matched.yaml") == 2
    assert "cpt-u75-15M/final" in commands and "model_name_or_path=Qwen/Qwen2.5-0.5B" in commands
    assert "run_name=sft-on-base" in commands
    sys.argv[1] = "stage2"
    run.main()
    commands = capsys.readouterr().out
    assert commands.count("per_device_batch_size=1") == 5
    assert commands.count("save_steps=20") == 4
    assert "save_steps=25" in commands
    sys.argv.append("--lora")
    with pytest.raises(SystemExit, match="full PyTorch"):
        run.main()


def test_window_enables_checkpointing_once_then_stops():
    from train.sft import TrainingWindow

    cfg = load_config("configs/sft_matched.yaml")
    assert cfg["max_train_examples"] == 10517 and cfg["examples_per_step"] == 64
    callback = TrainingWindow(cfg, 165)
    args = SimpleNamespace(device=SimpleNamespace(type="cpu"), do_eval=True)
    state = SimpleNamespace(global_step=74, max_steps=165)
    control = SimpleNamespace(should_training_stop=False)
    model = Mock()
    callback.on_train_begin(args, state, control)
    callback.on_step_begin(args, state, control, model)
    model.activation_checkpointing_enable.assert_not_called()
    for step in (75, 99):
        state.global_step = step
        callback.on_step_begin(args, state, control, model)
        callback.on_step_end(args, state, control)
        assert not control.should_training_stop
    model.activation_checkpointing_enable.assert_called_once_with(activation_checkpointing_kwargs={"use_reentrant": False})
    state.global_step = 100
    callback.on_step_end(args, state, control)
    assert control.should_training_stop and control.should_evaluate and control.should_save
    assert state.max_steps == 165
    with pytest.raises(ValueError, match="boundary"):
        callback.on_train_begin(args, state, control)
    for invalid in (0, 166, True, 3.5):
        with pytest.raises(ValueError):
            TrainingWindow({**cfg, "stop_after_updates": invalid}, 165)


def test_card_uses_observed_counts_and_hides_paths(tmp_path, monkeypatch):
    cfg = dict(run_name="sft-on-cpt", model_name_or_path="/private/path/cpt/final", train_examples=10517,
               total_steps=165, examples_per_step=64, num_train_epochs=1)
    window = dict(run="sft-on-cpt", original_pool=10517, scheduled_updates=165, updates=100, examples=6400)
    (tmp_path / "final").mkdir()
    (tmp_path / "resolved_config.json").write_text(json.dumps(cfg))
    (tmp_path / "trainer_state.json").write_text('{"global_step":100,"max_steps":165}')
    (tmp_path / "sft_summary.json").write_text('{"resumed_from":"checkpoint-75","train_runtime_hours":0.25}')
    monkeypatch.setattr(sys, "argv", ["push_model", "--run", str(tmp_path), "--kind", "sft",
                                     "--repo", "test/chat", "--card-only"])
    with pytest.raises(ValueError, match="Partial"):
        push_model.main()
    record = tmp_path / "training_window.json"
    record.write_text(json.dumps(window))
    push_model.main()
    card = (tmp_path / "final/README.md").read_text()
    assert "6400 bilingual" in card and "| training_pool | 10517 |" in card
    assert "| completed_updates | 100 |" in card and "| scheduled_updates | 165 |" in card
    assert "resume_runtime_hours" in card and "num_train_epochs" not in card
    assert "/private/" not in card
    record.write_text(json.dumps({**window, "examples": 10517}))
    with pytest.raises(ValueError, match="disagrees"):
        push_model.main()


def test_retained_candidate_does_not_restart_completed_sft(tmp_path):
    cfg = dict(run_name="test", model_name_or_path="org/model", sft_dir="sft", stop_after_updates=3)
    (tmp_path / "sft").mkdir()
    for split in ("train", "val"):
        (tmp_path / "sft" / f"{split}.jsonl").write_text("{}")
    out = tmp_path / "run"
    assert prepare_run(out, cfg, tmp_path, stage="sft", engine="torch")
    (out / "checkpoint-3").mkdir()
    (out / "final").mkdir()
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        (out / "final" / name).write_text("{}")
    (out / "trainer_state.json").write_text('{"global_step":3,"max_steps":5}')
    (out / "sft_summary.json").write_text('{"train_runtime_hours":0.1}')
    assert not prepare_run(out, cfg, tmp_path, stage="sft", engine="torch")


def test_pinned_wikitext_uses_requested_revision(monkeypatch):
    import datasets
    from eval.perplexity import load_docs

    load = Mock(return_value=[{"text": "sample"}])
    monkeypatch.setattr(datasets, "load_dataset", load)
    assert load_docs("hf:wikitext", "frozen") == ["sample"]
    assert load.call_args.kwargs["revision"] == "frozen"


def test_standalone_report_omits_unmatched_rq2(tmp_path, monkeypatch):
    from eval import aggregate

    monkeypatch.setattr(sys, "argv", ["aggregate", "--results", str(tmp_path),
                                     "--models", "step125", "base", "instruct"])
    aggregate.main()
    assert json.loads((tmp_path / "summary.json").read_text())["rq2"] is None
    assert "## RQ2" not in (tmp_path / "report_tables.md").read_text()
