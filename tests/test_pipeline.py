"""Runner checks use temporary paths and never launch training or an external service."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import run
from eval import credentials


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "REPO", str(tmp_path))
    monkeypatch.setattr(credentials, "ENV_FILE", tmp_path / ".env")
    for name in credentials.KEY_NAMES.values():
        monkeypatch.delenv(name, raising=False)
    args = SimpleNamespace(root=str(tmp_path / "work"), dry_run=False, engine="torch",
                           judge_backend="openai", judge_model=None, direct=False,
                           no_calibrate=False, lora=False, translation_source="flores", a1=str(tmp_path))
    return run.Pipeline(args)


def test_stage4_uses_local_provider_without_passing_secrets_to_commands(pipeline, monkeypatch, capsys):
    credentials.ENV_FILE.write_text("OPENAI_API_KEY=local-test-key\nHF_TOKEN=unrelated-test-key\n")
    call = Mock(return_value=0)
    monkeypatch.setattr(run.subprocess, "call", call)
    assert pipeline.judge("generations")
    pointwise, pairwise, spotcheck = call.call_args_list
    for invocation in (pointwise, pairwise):
        cmd = invocation.args[0]
        assert cmd[cmd.index("--backend") + 1] == "openai"
        assert "--batch" in cmd
    assert "--backend" not in spotcheck.args[0]
    pipeline.a.dry_run = True
    assert pipeline.judge("generations")
    preview = capsys.readouterr().out
    assert "--backend openai" in preview
    assert "test-key" not in preview
    for invocation in call.call_args_list:
        assert "test-key" not in " ".join(invocation.args[0])
        assert "OPENAI_API_KEY" not in invocation.kwargs["env"]
        assert invocation.kwargs["env"].get("HF_TOKEN") != "unrelated-test-key"
    assert "OPENAI_API_KEY" not in run.os.environ


def test_stage4_next_commands_keep_experiment_root_and_budget(pipeline, tmp_path, capsys):
    pipeline.a.root = str(tmp_path / "matched runs")
    pipeline.a.budget = "balanced"
    pipeline.a.dry_run = True
    run.Pipeline(pipeline.a).stage4()
    instructions = capsys.readouterr().out.split("Next (manual):")[-1]
    root = f'"{pipeline.a.root}"' if run.IS_WIN else f"'{pipeline.a.root}'"
    for command in ("publish", "demo"):
        assert f"python run.py {command} --root {root} --budget balanced" in instructions
    assert "--hf-user YOUR_NAMESPACE --dry-run" in instructions


def test_stage4_without_credentials_skips_scoring(pipeline, capsys):
    pipeline.run = Mock()
    assert not pipeline.judge("generations")
    pipeline.run.assert_not_called()
    pipeline.a.dry_run = True
    pipeline.judge("generations")
    assert "--backend openai --batch" in capsys.readouterr().out


def test_dry_run_creates_nothing(pipeline, tmp_path, monkeypatch):
    monkeypatch.setattr(run.sys, "argv", ["run.py", "setup", "--dry-run"])
    monkeypatch.chdir(tmp_path)
    run.main()
    run.sys.argv[1:] = ["all", "--dry-run", "--a1", ".", "--root", pipeline.root]
    run.main()
    assert not list(tmp_path.iterdir())


def test_balanced_budget_follows_data_through_sft(pipeline, capsys):
    pipeline.a.budget = "balanced"
    pipeline.a.dry_run = True
    balanced = run.Pipeline(pipeline.a)
    balanced.stage1()
    balanced.stage2()
    balanced.stage3()
    preview = capsys.readouterr().out
    assert preview.count("--total-tokens 15000000") == 1
    assert preview.count("--total-tokens 2500000") == 4
    for ratio in (50, 75, 90, 100):
        assert f"train_dir=mixtures/u{ratio}_2.5M" in preview
    assert "train_dir=mixtures/u75_15M" in preview
    assert str(Path(pipeline.runs, "cpt-u75-15M", "final")) in preview
    assert "cpt-u75-30M" not in preview


@pytest.mark.parametrize("command", ["stage2", "publish"])
def test_standard_budget_rejects_balanced_root(pipeline, command):
    root = Path(pipeline.root)
    root.mkdir()
    (root / "stage1.ok").touch()
    (root / "data_inputs.json").write_text('{"budget":"balanced"}')
    pipeline.a.hf_user = "test"
    pipeline.run = Mock()
    with pytest.raises(SystemExit, match="--budget"):
        getattr(pipeline, command)()
    pipeline.run.assert_not_called()


def test_missing_profile_still_falls_back_to_torch(pipeline):
    pipeline.a.engine = "mlx"
    pipeline.run = Mock(side_effect=[False, True])
    pipeline.cpt("config.yaml", "fresh", [])
    assert [call.args[1] for call in pipeline.run.call_args_list] == ["train.cpt_mlx", "train.cpt"]


def test_failed_resume_leaves_existing_mlx_run_intact(pipeline):
    pipeline.a.engine = "mlx"
    path = Path(pipeline.runs, "existing")
    path.mkdir(parents=True)
    pipeline.run = Mock(return_value=False)
    with pytest.raises(SystemExit, match="existing"):
        pipeline.cpt("config.yaml", "existing", [])
    assert path.exists() and pipeline.run.call_count == 1


def test_torch_calibration_never_runs_mlx(pipeline):
    pipeline.need = Mock()
    pipeline.run = Mock()
    pipeline.calibrate()
    args = pipeline.run.call_args.args
    assert args[args.index("--engines") + 1] == "torch" and "mlx" not in args


def test_no_calibrate_ignores_existing_profile(pipeline, monkeypatch):
    pipeline.a.engine = "auto"
    pipeline.a.no_calibrate = True
    path = Path(pipeline.profile)
    path.parent.mkdir()
    path.write_text(json.dumps({"cpt": {"engine": "mlx"}}))
    assert pipeline.engine() == "torch"
    call = Mock(return_value=0)
    monkeypatch.setattr(run.subprocess, "call", call)
    pipeline.run("-m", "train.cpt")
    assert not call.call_args.kwargs["env"].get("HW_PROFILE")


def test_stage1_fails_closed(pipeline, tmp_path, monkeypatch):
    for split in ("train", "test", "val"):
        (tmp_path / f"{split}.txt").write_text(split)
    prompts = tmp_path / "eval" / "prompts.jsonl"
    prompts.parent.mkdir()
    prompts.write_text("frozen")
    monkeypatch.setattr(run, "load_prompts", lambda path: [])
    monkeypatch.setattr(run, "translation_source", lambda rows: "flores")
    monkeypatch.setattr(run.subprocess, "call", lambda cmd, **kw: int("pytest" in cmd))
    with pytest.raises(SystemExit, match="pytest"):
        pipeline.stage1()
    with pytest.raises(SystemExit, match="stage1"):
        pipeline.stage2()


def test_data_identity_changes_when_prompts_or_a1_change(pipeline, tmp_path):
    for split in ("train", "test", "val"):
        (tmp_path / f"{split}.txt").write_text(split)
    prompts = tmp_path / "prompts"
    prompts.write_text("original")
    pipeline.bind_data(tmp_path, prompts)
    prompts.write_text("different")
    with pytest.raises(SystemExit, match="--root"):
        pipeline.bind_data(tmp_path, prompts)
    prompts.write_text("original")
    (tmp_path / "test.txt").write_text("new")
    with pytest.raises(SystemExit, match="--root"):
        pipeline.bind_data(tmp_path, prompts)


def test_generation_cache_checks_content_and_settings(tmp_path):
    from artifacts import file_digest
    from eval.generate import reusable_output

    path, metadata = tmp_path / "model.jsonl", tmp_path / "model.meta.json"
    settings = {"model": "test", "prompts": "original"}
    path.write_text('{"response":"answer"}\n')
    metadata.write_text(json.dumps({**settings, "output_digest": file_digest(path)}))
    assert reusable_output(path, metadata, settings)
    assert not reusable_output(path, metadata, {**settings, "prompts": "different"})
    path.write_text('{"response":"changed"}\n')
    assert not reusable_output(path, metadata, settings)


def test_perplexity_cache_checks_source_model_and_budget(tmp_path, monkeypatch):
    from eval import perplexity

    model = tmp_path / "model"
    model.mkdir()
    weights = model / "model.safetensors"
    weights.write_bytes(b"weights")
    data = tmp_path / "test.txt"
    data.write_text("text")
    load = Mock(return_value=(object(), Mock()))
    monkeypatch.setattr(perplexity, "load", load)
    monkeypatch.setattr(perplexity, "build_stream", lambda *args: (None, 3, 1))
    monkeypatch.setattr(perplexity, "strided_nll", lambda *args: (2, 2))
    argv = ["perplexity", "--model", f"test={model}", "--out", str(tmp_path),
            "--dataset", f"ur={data}", "--max-tokens", "5"]
    monkeypatch.setattr(run.sys, "argv", argv)
    perplexity.main()
    perplexity.main()
    assert load.call_count == 1
    data.write_text("changed")
    perplexity.main()
    weights.write_bytes(b"updated")
    perplexity.main()
    argv[-1] = "6"
    perplexity.main()
    assert load.call_count == 4


def test_hf_login_uses_same_home_across_roots(pipeline, tmp_path, monkeypatch):
    call = Mock()
    monkeypatch.setattr(run.subprocess, "run", call)
    pipeline.hf_login()
    pipeline.a.root = str(tmp_path / "different")
    second = run.Pipeline(pipeline.a)
    assert [item.args[0][-1] for item in call.call_args_list] == ["login", "whoami"]
    assert call.call_args.kwargs["env"]["HF_HOME"] == second.env["HF_HOME"]


@pytest.mark.parametrize("public,was_private", [(True, True), (False, True), (False, False)])
def test_hub_visibility(tmp_path, monkeypatch, public, was_private):
    import huggingface_hub
    from train import push_model

    (tmp_path / "final").mkdir()
    (tmp_path / "resolved_config.json").write_text("{}")
    argv = ["push_model", "--run", str(tmp_path), "--repo", "test/repo", "--kind", "cpt"]
    monkeypatch.setattr(run.sys, "argv", argv + (["--public"] if public else []))
    api = Mock()
    api.model_info.side_effect = [SimpleNamespace(private=was_private), SimpleNamespace(private=not public)]
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    with pytest.raises(SystemExit, match="incomplete final export"):
        push_model.main()
    api.create_repo.assert_not_called()
    for filename in ("final/config.json", "final/tokenizer.json", "final/model.safetensors", "trainer_state.json"):
        (tmp_path / filename).write_text("{}")
    (tmp_path / "cpt_summary.json").write_text('{"train_runtime_hours": 1}')
    if not public and not was_private:
        with pytest.raises(SystemExit, match="already public"):
            push_model.main()
        api.upload_folder.assert_not_called()
    else:
        push_model.main()
        api.upload_folder.assert_called_once()
        assert api.update_repo_settings.called == public


@pytest.mark.parametrize("budget,main,comparison", [("standard", "30M", "5M"), ("balanced", "15M", "2.5M")])
@pytest.mark.parametrize("question", ["RQ1", "RQ2"])
def test_comparisons_only_allow_intended_change(pipeline, question, budget, main, comparison):
    pipeline.a.budget = budget
    pipeline = run.Pipeline(pipeline.a)
    names = ["abl-u50", "abl-u75"] if question == "RQ1" else ["sft-on-cpt", "sft-on-base"]
    for name in names:
        path = Path(pipeline.runs, name, "run_inputs.json")
        path.parent.mkdir(parents=True)
        recipe = {"run_name": name, "method": "full", "data": {"train": "same", "val": "same"}}
        if question == "RQ1":
            recipe["train_dir"] = f"mixtures/{name.removeprefix('abl-')}_{comparison}"
            recipe["data"]["train"] = name
        else:
            cpt = Path(pipeline.runs, f"cpt-u75-{main}", "final")
            if name == "sft-on-cpt":
                cpt.mkdir(parents=True)
                (cpt / "model.safetensors").write_bytes(b"weights")
                recipe.update(model_name_or_path=str(cpt), model_files=run.model_files(cpt))
            else:
                recipe.update(model_name_or_path="Qwen/Qwen2.5-0.5B", model_files={})
        path.write_text(json.dumps(recipe))
    pipeline.check_comparison(question, names)
    if question == "RQ2":
        (cpt / "model.safetensors").write_bytes(b"changed")
        with pytest.raises(SystemExit, match="RQ2 checkpoint"):
            pipeline.check_comparison(question, names)
        (cpt / "model.safetensors").write_bytes(b"weights")
    recipe["data"]["val"] = "other"
    path.write_text(json.dumps(recipe))
    with pytest.raises(SystemExit, match=question + ".*data"):
        pipeline.check_comparison(question, names)


def test_changed_tokenization_source_rejected(tmp_path):
    from data_prep.build_mixture import tokenized

    source = tmp_path / "train.jsonl"
    source.write_text("changed")
    (tmp_path / "source.sha256").write_text("old")
    with pytest.raises(SystemExit, match="tokenization input"):
        tokenized(source, tmp_path, None, 1)


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("supports_tail", [True, False])
def test_strided_loss_matches_all_token_logits(batch_size, supports_tail):
    """Exercise internal EOS, a partial final window and a legacy forward signature."""
    import torch
    from eval.perplexity import strided_nll

    class FullModel(torch.nn.Module):
        device = torch.device("cpu")

        def forward(self, input_ids, attention_mask, use_cache):
            assert not use_cache
            logits = torch.nn.functional.one_hot(input_ids, num_classes=5).float()
            return SimpleNamespace(logits=logits)

    class TailModel(FullModel):
        def forward(self, input_ids, attention_mask, use_cache, logits_to_keep=0):
            widths.append(logits_to_keep)
            return super().forward(input_ids[:, -logits_to_keep:], attention_mask, use_cache)

    widths = []
    ids = torch.tensor([0, 1, 1, 2, 0, 3, 4, 2, 2, 1, 3, 1, 1, 3, 0, 4, 2, 1, 2, 2, 0, 1])
    labels = ids[1:]
    scores = torch.nn.functional.one_hot(ids[:-1], num_classes=5).float()
    expected = torch.nn.functional.cross_entropy(scores, labels, ignore_index=0, reduction="sum")
    model = TailModel() if supports_tail else FullModel()
    loss, count = strided_nll(model, ids, eos_id=0, context=8, stride=4, batch_size=batch_size)
    assert loss == pytest.approx(expected.item())
    assert count == int((labels != 0).sum())
    if supports_tail:
        assert widths[0] == 8 and widths[-1] < 8


def test_pending_batches_defer_review_and_prefer_selected_provider(pipeline, monkeypatch):
    credentials.ENV_FILE.write_text("OPENAI_API_KEY=test\nGEMINI_API_KEY=other\n")
    call = Mock(side_effect=[run.PENDING, run.PENDING])
    monkeypatch.setattr(run.subprocess, "call", call)
    with pytest.raises(SystemExit) as exc:
        pipeline.judge("generations")
    assert exc.value.code == run.PENDING
    assert call.call_count == 2
    for invocation in call.call_args_list:
        cmd = invocation.args[0]
        assert "--batch" in cmd and "openai" in cmd and "spotcheck" not in cmd


def test_explicit_direct_and_alternative_judges(pipeline, monkeypatch):
    credentials.ENV_FILE.write_text("OPENAI_API_KEY=test\nGROQ_API_KEY=other\n")
    call = Mock(return_value=0)
    monkeypatch.setattr(run.subprocess, "call", call)
    pipeline.a.direct = True
    pipeline.a.judge_model = "gpt-4.1"
    pipeline.judge("generations")
    cmd = call.call_args_list[0].args[0]
    assert "gpt-4.1" in cmd and "--batch" not in cmd
    pipeline.a.judge_model = None
    pipeline.a.judge_backend = "groq"
    pipeline.a.direct = False
    pipeline.judge("generations")
    cmd = call.call_args_list[3].args[0]
    assert "groq" in cmd and "--batch" not in cmd and "--rpm" in cmd


def test_demo_comparison_is_optional(pipeline):
    pipeline.a.model = "example/original"
    pipeline.a.primary_label = None
    pipeline.a.compare_model = []
    pipeline.a.compare_label = []
    pipeline.a.share = False
    pipeline.run = Mock()
    pipeline.demo()
    assert pipeline.run.call_args.args[1:] == ("--model", "example/original")
    pipeline.a.compare_model = ["example/pilot"]
    pipeline.a.compare_label = ["New pilot"]
    pipeline.demo()
    assert pipeline.run.call_args.args[1:] == (
        "--model", "example/original", "--compare-model", "example/pilot", "--compare-label", "New pilot")
    pipeline.a.primary_label = "Bilingual"
    pipeline.a.compare_model = ["example/conversation", "example/reference"]
    pipeline.a.compare_label = ["Conversation", "Reference"]
    pipeline.demo()
    assert pipeline.run.call_args.args[1:] == (
        "--model", "example/original", "--primary-label", "Bilingual",
        "--compare-model", "example/conversation", "--compare-model", "example/reference",
        "--compare-label", "Conversation", "--compare-label", "Reference")
