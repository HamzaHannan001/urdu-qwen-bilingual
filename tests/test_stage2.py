"""Stage 2 checks. Unit tests always run; run checks need --work <dir> (smoke_stage2.sh)."""
import json
import os

from train.config import load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_config_inheritance_and_overrides():
    cfg = load_config(os.path.join(ROOT, "configs/cpt_ablation.yaml"),
                      ["train_dir=mixtures/u50_25M", "lora.r=16", "learning_rate=1e-4"])
    assert cfg["model_name_or_path"] == "Qwen/Qwen2.5-0.5B"   # inherited from cpt_main
    assert cfg["train_dir"] == "mixtures/u50_25M" and cfg["eval_steps"] == 25
    assert cfg["lora"]["r"] == 16 and cfg["lora"]["alpha"] == 128  # nested override keeps siblings
    assert cfg["learning_rate"] == 1e-4


def test_collate_keeps_eos_labels():
    from train.cpt import collate
    batch = collate([{"input_ids": [1, 151643, 2]}, {"input_ids": [3, 4, 151643]}])
    assert (batch["labels"] == batch["input_ids"]).all()  # EOS separators are trained, not masked


def _summary(work, run):
    return json.load(open(os.path.join(work, "runs", run, "cpt_summary.json")))


def test_full_run(work):
    s = _summary(work, "tiny-full")
    assert s["grad_accum"] == 2 and s["tokens_per_step"] == 4096  # 4096 / (2 x 1024)
    assert s["before"]["eval_ur_loss"] > s["after"]["eval_ur_loss"]   # learning happened
    assert "eval_en_loss" in s["after"] and "eval_ur_ppl" in s["after"]
    assert os.path.exists(os.path.join(work, "runs/tiny-full/final/model.safetensors"))
    state = json.load(open(os.path.join(work, "runs/tiny-full/checkpoint-8/trainer_state.json")))
    assert state["global_step"] == 8


def test_lora_merged(work):
    final = os.path.join(work, "runs/tiny-lora/final")
    assert os.path.exists(os.path.join(final, "model.safetensors"))
    assert not os.path.exists(os.path.join(final, "adapter_config.json"))  # merged, plain checkpoint


def test_benchmark(work):
    b = _summary(work, "tiny-full-benchmark")["benchmark"]
    assert b["tokens_per_sec"] > 0 and "100M" in b["projected_hours"]


def test_plot(work):
    assert os.path.exists(os.path.join(work, "figs/curves.png"))
