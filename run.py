#!/usr/bin/env python3
"""Run the whole project on this machine: setup, data, CPT, SFT, evaluation, demo.

    python run.py setup                      # once: .venv, PyTorch for this hardware, packages, device check
    python run.py download-a1-corpus         # verified text splits in work/train_data
    python run.py all                        # every stage in order
    python run.py stage1                     # or use --a1 <existing folder>
    python run.py calibrate                  # measure speed, save work/hw_profile.json (stage2 runs it if missing)
    python run.py stage2 | stage3 | stage4
    python run.py demo
    python run.py publish --hf-user <name>   # upload the 3 models + model cards to the HF Hub (private)
    python run.py check                      # show the device and the settings training would use

Works the same on macOS (Apple silicon, MPS or MLX), Linux and Windows (CUDA or CPU). Uses only
the standard library, so it runs before the venv exists; every step runs inside .venv.

Re-run the same command after any interruption: finished steps are skipped and training resumes
from its last checkpoint. Outputs go to <repo>/work unless --root is given.

Budgets (use --budget balanced with a separate --root for the shorter experiment):
  main CPT     30M tokens (balanced: 15M), 75% Urdu
  RQ1          4 Urdu ratios (50/75/90/100%) x 5M tokens (balanced: 2.5M each)
  SFT          15,000 conversations, 1 epoch; both RQ2 runs identical
  perplexity   200k tokens per dataset
"""
import argparse
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

from artifacts import file_digest, model_files
from data_prep.download_a1 import download_corpus
from data_prep.prompts import load_prompts, translation_source
from eval.credentials import KEY_NAMES, judge_keys
from eval.openai_batch import PENDING

REPO = os.path.dirname(os.path.abspath(__file__))
IS_WIN = os.name == "nt"
IS_MAC = sys.platform == "darwin"

ABL_RATIOS = (50, 75, 90, 100)


class CptBudget(NamedTuple):
    main: int
    comparison: int

    @property
    def main_mix(self) -> str:
        return f"u75_{self.main / 1e6:g}M"

    @property
    def main_run(self) -> str:
        return f"cpt-u75-{self.main / 1e6:g}M"

    def mixture(self, ratio: int) -> str:
        return f"u{ratio}_{self.comparison / 1e6:g}M"


BUDGETS = {"standard": CptBudget(30_000_000, 5_000_000), "balanced": CptBudget(15_000_000, 2_500_000)}
ENGLISH_TOKENS = "12e6"            # covers the largest English share (7.5M in the main mixture)
PPL_TOKENS = "200000"


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.budget_name = getattr(a, "budget", "standard")
        self.budget = BUDGETS[self.budget_name]
        self.replay_mac = getattr(a, "replay_mac", False)
        if self.replay_mac and (self.budget_name != "balanced" or a.engine != "torch" or a.lora):
            raise SystemExit("--replay-mac requires --budget balanced with full PyTorch training")
        self.root = os.path.abspath(os.path.expanduser(a.root))
        self.data = os.path.join(self.root, "data")
        self.runs = os.path.join(self.root, "runs")
        self.results = os.path.join(self.root, "results")
        self.figs = os.path.join(self.root, "figures")
        self.profile = os.path.join(self.root, "hw_profile.json")
        self.venv = os.path.join(REPO, ".venv")
        self.py = os.path.join(self.venv, "Scripts", "python.exe") if IS_WIN else os.path.join(self.venv, "bin", "python")
        self.env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false",
                        HF_HOME=os.environ.get("HF_HOME", os.path.join(REPO, "work", "hf_cache")),
                        HF_HUB_DISABLE_SYMLINKS_WARNING="1", PYTORCH_ENABLE_MPS_FALLBACK="1")

    # ---- helpers ---------------------------------------------------------------------------------
    @staticmethod
    def step(msg):
        print(f"\n=== {msg} ===", flush=True)

    def run(self, *args, check=True):
        """Run `python <args>` inside the venv. Returns True on success."""
        rc = self.run_status(*args)
        if rc != 0 and check:
            sys.exit(f"FAILED (exit {rc}): python {' '.join(map(str, args))}")
        return rc == 0

    def run_status(self, *args):
        cmd = [self.py, *map(str, args)]
        if self.a.dry_run:
            print("  " + " ".join(f'"{c}"' if " " in c else c for c in ["python", *map(str, args)]))
            return 0
        env = dict(self.env)
        env.pop("HW_PROFILE", None)
        if not self.a.no_calibrate and os.path.exists(self.profile):
            env["HW_PROFILE"] = self.profile
        return subprocess.call(cmd, cwd=REPO, env=env)

    def done(self, path, what):
        if not self.a.dry_run and os.path.exists(path):
            print(f"skip (done): {what}")
            return True
        return False

    def need(self, path, hint):
        if not self.a.dry_run and not os.path.exists(path):
            sys.exit(f"Missing: {path}\n  -> {hint}")

    def p(self, *parts):
        return os.path.join(*parts)

    # ---- setup -----------------------------------------------------------------------------------
    def setup(self):
        if sys.version_info < (3, 10):
            sys.exit("Python 3.10+ is required (3.12 recommended).")
        self.step("virtual environment")
        if not self.a.dry_run and not os.path.exists(self.py):
            subprocess.check_call([sys.executable, "-m", "venv", self.venv])
        self.run("-m", "pip", "install", "-q", "--upgrade", "pip")

        self.step("PyTorch for this machine")
        has_nvidia = shutil.which("nvidia-smi") is not None
        lock = self.p(REPO, "requirements-lock.txt")
        pinned = IS_MAC and os.path.exists(lock)
        if pinned:
            print("Using the locked Mac environment")
        elif IS_MAC:
            self.run("-m", "pip", "install", "-q", "torch")
        elif has_nvidia:
            ok = any(self.run("-m", "pip", "install", "-q", "torch", "--index-url",
                              f"https://download.pytorch.org/whl/{cu}", check=False) for cu in ("cu128", "cu126"))
            if not ok:
                sys.exit("Could not install CUDA PyTorch; install it from pytorch.org, then re-run setup.")
        else:
            self.run("-m", "pip", "install", "-q", "torch", "--index-url", "https://download.pytorch.org/whl/cpu")

        self.step("project packages")
        if pinned:
            print("installing the pinned versions from requirements-lock.txt")
            self.run("-m", "pip", "install", "-q", "-r", lock)
        else:
            self.run("-m", "pip", "install", "-q", "-r", self.p(REPO, "requirements.txt"))
        if not pinned and IS_MAC and platform.machine() == "arm64":
            if not self.run("-m", "pip", "install", "-q", "mlx", "mlx-lm", check=False):
                print("note: MLX not installed; calibration will compare PyTorch settings only")
        if has_nvidia and not self.run("-m", "pip", "install", "-q", "bitsandbytes", check=False):
            print("note: bitsandbytes not installed; 8-bit AdamW unavailable")

        self.run("-m", "pip", "check")
        self.step("device check")
        self.run("-m", "train.device")
        if not self.a.dry_run:
            print("Setup done. Use python run.py hf-login before accessing gated datasets.")

    def hf_login(self):
        """Authenticate the same HF_HOME that the pipeline uses, independent of --root."""
        hf = Path(self.py).with_name("hf.exe" if IS_WIN else "hf")
        for action in ("login", "whoami"):
            if self.a.dry_run:
                print(hf, "auth", action)
            else:
                subprocess.run([hf, "auth", action], cwd=REPO, env=self.env, check=True)

    def check(self):
        self.run("-m", "train.device")
        if not self.a.no_calibrate and os.path.exists(self.profile):
            print("\ncalibrated profile:", self.profile)
            print(open(self.profile).read())
        else:
            print("\nno calibrated profile yet (python run.py calibrate)")

    # ---- stage 1: data ---------------------------------------------------------------------------
    def bind_data(self, a1: Path, prompts: Path) -> None:
        """Keep resumable preprocessing tied to its original input files."""
        inputs = [a1 / f"{split}.txt" for split in ("train", "val", "test")]
        inputs += [prompts, Path(__file__).parent / "configs/sft_sources.yaml"]
        manifest = Path(self.root, "data_inputs.json")
        current = {"schema": "1"}
        if self.budget_name != "standard":
            current["budget"] = self.budget_name
        for path in inputs:
            current[path.name] = file_digest(path)
        if manifest.exists():
            if json.loads(manifest.read_text()) != current:
                raise SystemExit("Stage 1 inputs changed. Use a fresh --root.")
        else:
            if Path(self.data).exists() and any(Path(self.data).iterdir()):
                raise SystemExit("Unverified legacy data. Use a fresh --root to rebuild stage1.")
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(json.dumps(current, indent=2))
        # A failed repeat of Stage 1 must invalidate any previous successful check.
        Path(self.root, "stage1.ok").unlink(missing_ok=True)

    def check_budget(self) -> None:
        manifest = Path(self.root, "data_inputs.json")
        if manifest.is_file() and json.loads(manifest.read_text()).get("budget", "standard") != self.budget_name:
            raise SystemExit("CPT budget differs from Stage 1. Check --budget and --root.")

    def require_data(self) -> None:
        self.check_budget()
        if self.a.dry_run:
            return
        self.need(self.p(self.root, "stage1.ok"), "run stage1 and pass all data checks first")
        frozen = Path(self.root, "eval/prompts.jsonl")
        current = Path(REPO, "eval/prompts.jsonl")
        if not frozen.exists() or not current.exists() or frozen.read_bytes() != current.read_bytes():
            raise SystemExit("Frozen prompts differ from stage1. Restore the snapshot or use a fresh --root.")

    def a1_dir(self) -> Path:
        return Path(self.a.a1).expanduser().absolute() if self.a.a1 else Path(self.root, "train_data")

    def stage1(self):
        a1 = self.a1_dir()
        for split in ("train", "val", "test"):
            self.need(a1 / f"{split}.txt", "run download-a1-corpus or pass --a1 <existing folder>")
        d = self.data

        self.step("1/7 frozen evaluation prompts")
        prompts = Path(REPO, "eval/prompts.jsonl")
        if not self.done(prompts, "eval prompts"):
            self.run("-m", "data_prep.build_eval_prompts", "--translation-source", self.a.translation_source)
        if not self.a.dry_run:
            if translation_source(load_prompts(prompts)) != self.a.translation_source:
                raise SystemExit("Frozen prompts disagree with --translation-source. Check the intended snapshot.")
            self.bind_data(a1, prompts)
        self.step("2/7 Qwen tokenizer fertility")
        if not self.done(self.p(d, "reports", "fertility.json"), "fertility"):
            if not self.a.dry_run:
                os.makedirs(self.p(d, "reports"), exist_ok=True)
            self.run("-m", "data_prep.measure_fertility", "--input", self.p(a1, "test.txt"),
                     "--train-file", self.p(a1, "train.txt"), "--output", self.p(d, "reports", "fertility.json"))
        self.step("3/7 Urdu corpus: near-dedup, leak removal, decontamination")
        if not self.done(self.p(d, "urdu", "prepare_stats.json"), "Urdu corpus"):
            self.run("-m", "data_prep.prepare_urdu", "--a1-dir", a1, "--out", self.p(d, "urdu"))
        self.step("4/7 English replay (FineWeb-Edu, streamed)")
        if not self.done(self.p(d, "english", "fetch_stats.json"), "English replay"):
            self.run("-m", "data_prep.fetch_english", "--out", self.p(d, "english"), "--target-tokens", ENGLISH_TOKENS,
                     "--a1-test", self.p(a1, "test.txt"))
        self.step("5/7 validation sets and CPT mixtures")
        if not self.done(self.p(d, "mixtures", "val_en", "dataset_info.json"), "validation sets"):
            self.run("-m", "data_prep.build_mixture", "--data-root", d, "--build-val")
        if not self.done(self.p(d, "mixtures", self.budget.main_mix, "mixture_stats.json"), f"mixture {self.budget.main_mix}"):
            self.run("-m", "data_prep.build_mixture", "--data-root", d, "--urdu-ratio", "0.75", "--total-tokens", str(self.budget.main))
        for r in ABL_RATIOS:
            name = self.budget.mixture(r)
            if not self.done(self.p(d, "mixtures", name, "mixture_stats.json"), f"mixture {name}"):
                self.run("-m", "data_prep.build_mixture", "--data-root", d, "--urdu-ratio", str(r / 100),
                         "--total-tokens", str(self.budget.comparison))
        self.step("6/7 bilingual SFT data (downloads ~2 GB)")
        if not self.done(self.p(d, "sft", "sft_stats.json"), "SFT data"):
            self.run("-m", "data_prep.build_sft", "--out", self.p(d, "sft"), "--a1-test", self.p(a1, "test.txt"))
        self.step("7/7 data checks")
        if not self.a.dry_run:
            os.makedirs(self.p(self.root, "eval"), exist_ok=True)
            shutil.copy(self.p(REPO, "eval", "prompts.jsonl"), self.p(self.root, "eval", "prompts.jsonl"))
        self.run("-m", "pytest", "-q", "tests/test_stage1.py", "--work", self.root)
        if not self.a.dry_run:
            Path(self.root, "stage1.ok").touch()

    # ---- calibration -----------------------------------------------------------------------------
    def calibrate(self, force=True):
        self.need(self.p(self.data, "mixtures", self.budget.main_mix, "mixture_stats.json"), "run stage1 first")
        if not force and self.done(self.profile, "hardware calibration"):
            return
        self.step("calibration: fastest batch size and engine on this machine (~10-20 min)")
        stages = ["cpt"] + (["sft"] if os.path.exists(self.p(self.data, "sft", "train.jsonl")) else [])
        engines = ["torch"] if self.a.engine == "torch" or self.a.lora else ["torch", "mlx"]
        self.run("-m", "train.calibrate", "--data-root", self.data, "--out", self.profile, "--stages", *stages, "--engines", *engines,
                 "--set", f"train_dir=mixtures/{self.budget.main_mix}")

    def engine(self) -> str:
        if self.a.lora:
            return "torch"
        if self.a.engine != "auto":
            return self.a.engine
        if self.a.no_calibrate or not os.path.isfile(self.profile):
            return "torch"
        if self.a.dry_run:
            return "torch"  # Preview without starting native libraries.
        return subprocess.check_output(
            [self.py, "-m", "train.device", "--cpt-engine", self.profile],
            cwd=REPO, env=self.env, text=True,
        ).strip()

    def cpt(self, config, run_name, overrides):
        """One CPT run with the selected engine; an MLX failure falls back to PyTorch."""
        if self.replay_mac:
            overrides = [*overrides, "per_device_batch_size=1", "gradient_checkpointing=false",
                         "logging_steps=1", "precision=fp32", "optim=adamw_torch", "dataloader_num_workers=0",
                         "save_steps=20" if run_name.startswith("abl-") else "save_steps=25"]
        args = ["--config", config, "--data-root", self.data, "--runs-root", self.runs,
                "--set", f"run_name={run_name}", *overrides]
        lora = ["method=lora", "learning_rate=2.0e-4", "weight_decay=0.0"] if self.a.lora else []
        if self.engine() == "mlx":
            failed = Path(self.runs, run_name)
            existing = failed.exists()
            if self.run("-m", "train.cpt_mlx", *args, check=False):
                return
            if existing:
                raise SystemExit(f"MLX failed for existing run {run_name}. Preserving it for diagnosis.")
            if failed.is_dir():
                failed.rename(f"{failed}-mlx-failed-{time.time_ns()}")
            if run_name.startswith("abl-") and run_name != f"abl-u{ABL_RATIOS[0]}":
                raise SystemExit("MLX failed mid-comparison. Restart all RQ1 runs with one engine in a fresh root.")
            print(f"MLX run failed; retrying {run_name} and subsequent runs with PyTorch")
            self.a.engine = "torch"
        self.run("-m", "train.cpt", *args, *lora)

    # ---- stage 2: CPT ----------------------------------------------------------------------------
    def stage2(self):
        self.require_data()
        self.need(self.p(self.data, "mixtures", self.budget.main_mix, "mixture_stats.json"), "run stage1 first")
        if not self.a.no_calibrate and not self.replay_mac:
            self.calibrate(force=False)
        self.a.engine = self.engine()
        print(f"CPT engine: {self.a.engine}")
        self.step(f"main CPT run: 75% Urdu, {self.budget.main / 1e6:g}M tokens")
        self.cpt("configs/cpt_main.yaml", self.budget.main_run, [f"train_dir=mixtures/{self.budget.main_mix}"])
        self.run("-m", "train.plot_curves", self.p(self.runs, self.budget.main_run), "--out", self.p(self.figs, "cpt_main.png"))
        for r in ABL_RATIOS:
            self.step(f"RQ1 ablation: {r}% Urdu, {self.budget.comparison / 1e6:g}M tokens")
            self.cpt("configs/cpt_ablation.yaml", f"abl-u{r}", [f"train_dir=mixtures/{self.budget.mixture(r)}"])
        self.run("-m", "train.plot_curves", *[self.p(self.runs, f"abl-u{r}") for r in ABL_RATIOS],
                 "--out", self.p(self.figs, "rq1_curves.png"), "--rq1-table", self.p(self.figs, "rq1_table.md"))

    # ---- stage 3: SFT ----------------------------------------------------------------------------
    def stage3(self):
        self.require_data()
        self.need(self.p(self.data, "sft", "train.jsonl"), "run stage1 first")
        cpt_final = self.p(self.runs, self.budget.main_run, "final")
        self.need(self.p(cpt_final, "config.json"), "run stage2 first (main CPT run)")
        lora = ["method=lora", "learning_rate=1.0e-4"] if self.a.lora else []   # same for both RQ2 runs
        common = ["--data-root", self.data, "--runs-root", self.runs]
        for start in ("cpt", "base"):
            self.step(f"SFT on the {start} model")
            config = f"configs/sft_on_{start}.yaml"
            overrides = [f"model_name_or_path={cpt_final}"] if start == "cpt" else []
            if self.replay_mac:
                config = "configs/sft_matched.yaml"
                if start == "base":
                    overrides = ["run_name=sft-on-base", "model_name_or_path=Qwen/Qwen2.5-0.5B"]
            overrides.extend(lora)
            self.run("-m", "train.sft", "--config", config, *common, *(["--set", *overrides] if overrides else []))
        self.run("-m", "train.plot_curves", self.p(self.runs, "sft-on-cpt"), self.p(self.runs, "sft-on-base"),
                 "--out", self.p(self.figs, "sft_curves.png"))

    # ---- stage 4: evaluation ---------------------------------------------------------------------
    def check_comparison(self, question: str, names: list[str]) -> None:
        """Only the mixture (RQ1) or starting checkpoint (RQ2) should vary."""
        mixtures = {f"abl-u{r}": f"mixtures/{self.budget.mixture(r)}" for r in ABL_RATIOS}
        recipes = []
        for name in names:
            path = Path(self.runs, name, "run_inputs.json")
            self.need(path, f"rebuild {name} with recorded training inputs")
            recipe = json.loads(path.read_text(encoding="utf-8"))
            if recipe.get("run_name") != name or not recipe.get("data"):
                raise SystemExit(f"Missing or inconsistent run identity in {path}")
            del recipe["run_name"]
            if question == "RQ1":
                if name not in mixtures or recipe.get("train_dir") != mixtures[name]:
                    raise SystemExit(f"Unexpected RQ1 mixture for {name}")
                del recipe["train_dir"], recipe["data"]["train"]
            else:
                if name == "sft-on-cpt":
                    cpt = Path(self.runs, self.budget.main_run, "final")
                    if not recipe.get("model_files") or recipe["model_files"] != model_files(cpt):
                        raise SystemExit(f"RQ2 checkpoint differs from the CPT export at {cpt}.")
                elif recipe.get("model_name_or_path") != "Qwen/Qwen2.5-0.5B" or recipe.get("model_files"):
                    raise SystemExit("RQ2 control must start from the original Qwen base model.")
                del recipe["model_name_or_path"], recipe["model_files"]
            recipes.append(recipe)

        baseline = recipes[0]
        for name, recipe in zip(names[1:], recipes[1:]):
            changed = sorted(k for k in baseline.keys() | recipe.keys() if baseline.get(k) != recipe.get(k))
            if changed:
                raise SystemExit(f"Inconsistent {question} settings for {name}: {', '.join(changed)}")

    def stage4(self):
        self.require_data()
        R, runs = self.results, self.runs
        self.need(self.p(REPO, "eval", "prompts.jsonl"), "run stage1 first")
        for m in (self.budget.main_run, "sft-on-cpt", "sft-on-base"):
            self.need(self.p(runs, m, "final", "config.json"), "run stages 2 and 3 first")
        models = {"base": "Qwen/Qwen2.5-0.5B", "instruct": "Qwen/Qwen2.5-0.5B-Instruct",
                  "cpt": self.p(runs, self.budget.main_run, "final"), "sft-on-cpt": self.p(runs, "sft-on-cpt", "final"),
                  "sft-on-base": self.p(runs, "sft-on-base", "final")}
        rq1 = [f"abl-u{r}" for r in ABL_RATIOS]
        for name in rq1:
            self.need(self.p(runs, name, "final", "config.json"), "complete all four RQ1 ablations first")
        if not self.a.dry_run:
            self.check_comparison("RQ1", rq1)
            self.check_comparison("RQ2", ["sft-on-cpt", "sft-on-base"])
        models.update({m: self.p(runs, m, "final") for m in rq1})

        self.step("perplexity (Urdu test, English held-out, wikitext-103)")
        self.run("-m", "eval.perplexity", "--max-tokens", PPL_TOKENS, "--out", self.p(R, "ppl"),
                 "--dataset", f"ur={self.p(self.data, 'urdu', 'test.jsonl.gz')}",
                 "--dataset", f"en_fineweb={self.p(self.data, 'english', 'heldout.jsonl.gz')}",
                 "--dataset", "en_wikitext=hf:wikitext", *sum((["--model", f"{k}={v}"] for k, v in models.items()), []))

        self.step("generations on the 60 frozen prompts")
        gens = self.p(R, "generations")
        self.run("-m", "eval.generate", "--out", gens,
                 *sum((["--model", f"{k}={models[k]}"] for k in ("sft-on-cpt", "sft-on-base", "instruct")), []))
        self.run("-m", "eval.generate", "--out", gens, "--mode", "fewshot",
                 "--model", f"base={models['base']}", "--model", f"cpt={models['cpt']}")
        self.run("-m", "eval.auto_metrics", "--gens", gens, "--out", self.p(R, "auto_metrics.json"))

        self.step("LLM judge")
        if not self.judge(gens):
            sys.exit("Scoring incomplete. Re-run stage4 after configuring the judge.")

        self.step("tables, figures, RQ1/RQ2, failure candidates")
        self.run("-m", "eval.aggregate", "--results", R, "--models", "sft-on-cpt", "sft-on-base", "instruct", "base",
                 "cpt", "--rq2", "sft-on-cpt", "sft-on-base", "--rq1-base", "base",
                 *(["--rq1-models", *rq1] if rq1 else []))
        print(f"\nResults: {self.p(R, 'report_tables.md')}   figures: {self.p(R, 'figs')}, {self.figs}")
        options = ["--root", self.root, "--budget", self.budget_name]
        flags = subprocess.list2cmdline(options) if IS_WIN else shlex.join(options)
        print("Next (manual):\n"
              f"  1. Review a copy of {self.p(R, 'judge', 'spot_check.md')} and annotate {self.p(R, 'failure_candidates.md')}\n"
              f"  2. Preview Hub upload: python run.py publish {flags} --hf-user YOUR_NAMESPACE --dry-run\n"
              f"  3. Demo: python run.py demo {flags}")

    def judge(self, gens):
        provider = self.a.judge_backend
        if provider != "mock" and not self.a.dry_run and provider not in judge_keys(self.env):
            print(f"Set {KEY_NAMES[provider]} for Stage 4.")
            return False
        limits = {"gemini": ["--rpm", "8", "--workers", "1"], "groq": ["--rpm", "25", "--workers", "2"]}
        backend = ["--backend", provider, *limits.get(provider, [])]
        if provider == "openai" and not self.a.direct:
            backend.append("--batch")
        if self.a.judge_model:
            backend += ["--judge-model", self.a.judge_model]
        io = ["--gens", gens, "--out", self.p(self.results, "judge")]
        pending = False
        for kind, options in (
            ("pointwise", ["--models", "sft-on-cpt", "sft-on-base", "instruct", "base", "cpt"]),
            ("pairwise", ["--pair", "sft-on-cpt:instruct", "--pair", "sft-on-cpt:sft-on-base"]),
        ):
            status = self.run_status("-m", "eval.judge", kind, *backend, *options, *io)
            if status == PENDING:
                pending = True
            elif status:
                sys.exit(f"{kind} scoring failed. Check the judge output before retrying.")
        if pending:
            print("Batches pending. Repeat the same command to collect scores before reporting.")
            raise SystemExit(PENDING)
        return self.run("-m", "eval.judge", "spotcheck", "--n", "15", *io)

    def publish(self):
        """Upload the three deliverable models with generated model cards (private unless --public)."""
        self.check_budget()
        if not self.a.hf_user:
            sys.exit("Pass --hf-user <your Hugging Face username or organization>.")
        models = [(self.budget.main_run, "qwen2.5-0.5b-urdu-cpt", "cpt"), ("sft-on-cpt", "qwen2.5-0.5b-urdu-chat", "sft"),
                  ("sft-on-base", "qwen2.5-0.5b-urdu-sft-direct", "sft")]
        results = ["--results", self.results] if os.path.exists(self.p(self.results, "report_tables.md")) else []
        if not results:
            print("note: no evaluation results yet; model cards will lack the results table (re-run publish after stage4)")
        for run, repo, kind in models:
            if not self.a.dry_run and not os.path.exists(self.p(self.runs, run, "final", "config.json")):
                print(f"skip: {run} not trained yet")
                continue
            self.step(f"upload {run} -> {self.a.hf_user}/{repo}")
            self.run("-m", "train.push_model", "--run", self.p(self.runs, run), "--repo", f"{self.a.hf_user}/{repo}",
                     "--kind", kind, *results, *(["--public"] if self.a.public else []))

    def demo(self):
        model = self.a.model or self.p(self.runs, "sft-on-cpt", "final")
        if not self.a.model or os.path.isdir(model):
            self.need(self.p(model, "config.json"), "train the chat model first")
        args = ["--model", model]
        if self.a.primary_label is not None:
            args.extend(["--primary-label", self.a.primary_label])
        for path in self.a.compare_model:
            args.extend(["--compare-model", path])
        for label in self.a.compare_label:
            args.extend(["--compare-label", label])
        if self.a.share:
            args.append("--share")
        self.run(self.p(REPO, "demo", "app.py"), *args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["setup", "download-a1-corpus", "hf-login", "check", "all", "stage1",
                                        "calibrate", "stage2", "stage3", "stage4", "demo", "publish"])
    ap.add_argument("--budget", choices=BUDGETS, default="standard", help="CPT budgets for the selected output root")
    ap.add_argument("--replay-mac", action="store_true",
                    help="reproduce the balanced Mac CPT settings and matched 100-update SFT runs")
    ap.add_argument("--a1", help="Assignment 1 download and input directory (default: <root>/train_data)")
    ap.add_argument("--translation-source", choices=["flores", "opus"], default="flores")
    ap.add_argument("--root", default=os.path.join(REPO, "work"), help="output folder (default: <repo>/work)")
    ap.add_argument("--engine", choices=["auto", "torch", "mlx"], default="torch",
                    help="CPT engine (auto: whatever calibration chose)")
    ap.add_argument("--lora", action="store_true", help="LoRA instead of full fine-tuning (CPT and both SFT runs)")
    ap.add_argument("--no-calibrate", action="store_true", help="stage2: skip calibration, use per-device defaults")
    ap.add_argument("--model", help="demo: model folder or Hub id")
    ap.add_argument("--primary-label", help="demo: title of the first tab")
    ap.add_argument("--compare-model", action="append", default=[], help="demo: additional model folder or Hub ID (repeatable)")
    ap.add_argument("--compare-label", action="append", default=[], help="demo: one title per additional model, in order")
    ap.add_argument("--share", action="store_true", help="demo: temporary public link")
    ap.add_argument("--hf-user", help="publish: Hugging Face username or organization")
    ap.add_argument("--public", action="store_true", help="publish: make the Hub repos public (default private)")
    ap.add_argument("--judge-backend", choices=[*KEY_NAMES, "mock"], default="openai")
    ap.add_argument("--judge-model", help="Override the selected provider's judge model")
    ap.add_argument("--direct", action="store_true", help="Use synchronous OpenAI judging instead of Batch")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    a = ap.parse_args()

    pl = Pipeline(a)
    os.chdir(REPO)
    if a.command == "download-a1-corpus":
        return download_corpus(pl.a1_dir(), dry_run=a.dry_run)
    if a.command == "setup":
        return pl.setup()
    if not a.dry_run and not os.path.exists(pl.py):
        sys.exit("Run `python run.py setup` first.")
    if a.command == "hf-login":
        return pl.hf_login()
    if not a.dry_run:
        os.makedirs(pl.figs, exist_ok=True)
    t0 = time.time()
    if a.command == "check":
        return pl.check()
    if a.command == "demo":
        return pl.demo()
    if a.command == "publish":
        return pl.publish()
    if a.command == "calibrate":
        pl.require_data()
        return pl.calibrate(force=True)
    for stage in ("stage1", "stage2", "stage3", "stage4"):
        if a.command in ("all", stage):
            getattr(pl, stage)()
    print(f"\nFinished '{a.command}' in {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    main()
