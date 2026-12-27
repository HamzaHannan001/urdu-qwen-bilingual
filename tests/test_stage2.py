"""Stage 2 checks. Unit tests always run; run checks need --work <dir> (smoke_stage2.sh)."""
import json
import os

from train.config import load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_config_inheritance_and_overrides():
    cfg = load_config(os.path.join(ROOT, "configs/cpt_ablation.yaml"),
                      ["train_dir=mixtures/u50_5M", "lora.r=16", "learning_rate=1e-4"])
    assert cfg["model_name_or_path"] == "Qwen/Qwen2.5-0.5B"   # inherited from cpt_main
    assert cfg["train_dir"] == "mixtures/u50_5M" and cfg["eval_steps"] == 20 and cfg["tokens_per_step"] == 65536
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
    assert b["tokens_per_sec"] > 0 and "30M" in b["projected_hours"]


def test_plot(work):
    assert os.path.exists(os.path.join(work, "figs/curves.png"))


def test_device_resolve_fills_auto_only():
    from train import device
    cfg, src = device.resolve({"precision": "auto", "optim": "adamw_torch", "per_device_batch_size": 3}, "cpt",
                              profile={})
    assert src == {"precision": "default", "optim": "config", "per_device_batch_size": "config",
                   "dataloader_num_workers": "default"}
    assert cfg["optim"] == "adamw_torch" and cfg["per_device_batch_size"] == 3
    assert cfg["precision"] in ("bf16", "fp16", "fp32")


def test_device_resolve_uses_matching_profile():
    from train import device
    prof = {"device": {"kind": device.kind()}, "cpt": {"per_device_batch_size": 7, "precision": "fp32"}}
    cfg, src = device.resolve({"per_device_batch_size": "auto", "precision": "auto"}, "cpt", profile=prof)
    assert cfg["per_device_batch_size"] == 7 and src["per_device_batch_size"] == "profile"
    other = {"device": {"kind": "not-this-machine"}, "cpt": {"per_device_batch_size": 7}}
    cfg, src = device.resolve({"per_device_batch_size": "auto"}, "cpt", profile=other)
    assert src["per_device_batch_size"] == "default"    # a profile from another machine is ignored


def test_default_tables():
    from train import device
    assert device.default_batch_size("cpt", "mps", 32) == 4
    assert device.default_batch_size("cpt", "cuda", 8) == 1
    assert device.default_optim("mps") == "adamw_torch"
    assert device.default_precision("mps") == "fp32" and device.default_workers("mps") == 0


def test_calibration_profile(work):
    prof = json.load(open(os.path.join(work, "hw_profile.json")))
    assert prof["cpt"]["engine"] == "torch" and prof["cpt"]["per_device_batch_size"] in (1, 2)
    assert prof["cpt"]["tokens_per_sec"] > 0 and prof["trials"]["cpt"]
