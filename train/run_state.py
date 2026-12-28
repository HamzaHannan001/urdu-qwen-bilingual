"""Validate run provenance before either trainer skips or resumes a prior run."""
import json
import os
from pathlib import Path
from typing import Literal

from artifacts import file_digest, model_files


def _inputs(cfg: dict, data: Path, stage: str, engine: str, world_size: int) -> dict:
    inputs = {**cfg, "stage": stage, "engine": engine, "world_size": world_size}
    inputs.pop("retrain", None)
    if stage == "sft":
        inputs["data"] = {split: file_digest(data / cfg["sft_dir"] / f"{split}.jsonl")
                          for split in ("train", "val")}
    else:
        dirs = {"train": cfg["train_dir"], **(cfg.get("eval_dirs") or {})}
        inputs["data"] = {}
        for split, folder in dirs.items():
            files = sorted((data / folder).glob("data-*.arrow"))
            if not files:
                raise SystemExit(f"No packed Arrow data in {data / folder}")
            inputs["data"][split] = {p.name: file_digest(p) for p in files}

    # A regenerated local CPT export may have the same path and different weights.
    inputs["model_files"] = model_files(cfg["model_name_or_path"])
    return inputs


def require_export(out: Path, stage: str) -> None:
    final = out / "final"
    summary = out / f"{stage}_summary.json"
    files = [final / "config.json", final / "tokenizer.json", out / "trainer_state.json", summary]
    if (not all(p.is_file() and p.stat().st_size for p in files)
            or not any(p.stat().st_size for p in final.glob("model*.safetensors"))
            or "train_runtime_hours" not in json.loads(summary.read_text(encoding="utf-8"))):
        raise SystemExit(f"{out}: incomplete final export. Inspect it before retrying in a fresh root.")


def prepare_run(out_dir: str | Path, cfg: dict, data_root: str | Path, *,
                stage: Literal["cpt", "sft"], engine: Literal["torch", "mlx"], world_size: int = 1) -> bool:
    """Return False only for a matching, completed run. Never adopt unknown checkpoints."""
    out = Path(out_dir)
    inputs = _inputs(cfg, Path(data_root), stage, engine, world_size)
    manifest = out / "run_inputs.json"
    final = out / "final"
    has_checkpoint = any(p.is_dir() and p.name.removeprefix("checkpoint-").isdigit() for p in out.glob("checkpoint-*"))
    if manifest.exists():
        prior = json.loads(manifest.read_text(encoding="utf-8"))
        changed = {k for k in prior.keys() | inputs.keys() if prior.get(k) != inputs.get(k)}
        # The smoke tests deliberately extend a short run from six steps to eight.
        if has_checkpoint and 0 < prior.get("max_steps", -1) < inputs.get("max_steps", -1):
            changed.discard("max_steps")
        if changed:
            raise SystemExit(f"{out}: changed {', '.join(sorted(changed))}. Use a new run name or root.")
    elif has_checkpoint or final.exists():
        raise SystemExit(f"{out}: missing run_inputs.json. Use a new run name or root.")

    if has_checkpoint and cfg.get("retrain"):
        raise SystemExit(f"{out}: checkpoints exist. Use a new run name or root to train from scratch.")
    # A retained SFT checkpoint can be an evaluation candidate from an already completed window.
    finished_window = False
    if stage == "sft" and has_checkpoint and final.exists() and (out / "trainer_state.json").exists():
        state = json.loads((out / "trainer_state.json").read_text())
        end = cfg.get("stop_after_updates") or state.get("max_steps")
        finished_window = (end is not None and state.get("global_step") == end
                           and cfg.get("max_steps", -1) <= state.get("max_steps", 0))
    if final.exists() and (not has_checkpoint or finished_window) and not cfg.get("retrain"):
        require_export(out, stage)
        print(f"{cfg.get('run_name', out.name)} is already finished ({final}); skipping.")
        return False

    if int(os.environ.get("RANK", "0")) == 0:
        out.mkdir(parents=True, exist_ok=True)
        temp = manifest.with_suffix(".tmp")
        temp.write_text(json.dumps(inputs, indent=2, sort_keys=True), encoding="utf-8")
        temp.replace(manifest)
    return True
