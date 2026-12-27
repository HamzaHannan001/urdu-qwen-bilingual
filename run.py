#!/usr/bin/env python3
"""Run the whole project on this machine: setup, data, CPT, SFT, evaluation, demo.

    python run.py setup                      # once: .venv, PyTorch for this hardware, packages, device check
    python run.py all --a1 ~/data/train_data # every stage in order
    python run.py stage1 --a1 ~/data/train_data
    python run.py calibrate                  # measure speed, save work/hw_profile.json (stage2 runs it if missing)
    python run.py stage2 | stage3 | stage4
    python run.py demo
    python run.py publish --hf-user <name>   # upload the 3 models + model cards to the HF Hub (private)
    python run.py check                      # show the device and the settings training would use

Works the same on macOS (Apple silicon, MPS or MLX), Linux and Windows (CUDA or CPU). Uses only
the standard library, so it runs before the venv exists; every step runs inside .venv.

Re-run the same command after any interruption: finished steps are skipped and training resumes
from its last checkpoint. Outputs go to <repo>/work unless --root is given.

Budgets (the project's adopted plan; see docs/PROJECT_PLAN.md):
  main CPT     30M tokens, 75% Urdu
  RQ1          4 Urdu ratios (50/75/90/100%) x 5M tokens
  SFT          15,000 conversations, 1 epoch; both RQ2 runs identical
  perplexity   200k tokens per dataset
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.abspath(__file__))
IS_WIN = os.name == "nt"
IS_MAC = sys.platform == "darwin"

MAIN_TOKENS, MAIN_MIX, MAIN_RUN = "30e6", "u75_30M", "cpt-u75-30M"
ABL_TOKENS, ABL_RATIOS = "5e6", (50, 75, 90, 100)
ENGLISH_TOKENS = "12e6"            # covers the largest English share (7.5M in the main mixture)
PPL_TOKENS = "200000"


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.root = os.path.abspath(os.path.expanduser(a.root))
        self.data = os.path.join(self.root, "data")
        self.runs = os.path.join(self.root, "runs")
        self.results = os.path.join(self.root, "results")
        self.figs = os.path.join(self.root, "figures")
        self.profile = os.path.join(self.root, "hw_profile.json")
        self.venv = os.path.join(REPO, ".venv")
        self.py = os.path.join(self.venv, "Scripts", "python.exe") if IS_WIN else os.path.join(self.venv, "bin", "python")
        self.env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false",
                        HF_HOME=os.environ.get("HF_HOME", os.path.join(self.root, "hf_cache")),
                        HF_HUB_DISABLE_SYMLINKS_WARNING="1", PYTORCH_ENABLE_MPS_FALLBACK="1")

    # ---- helpers ---------------------------------------------------------------------------------
    @staticmethod
    def step(msg):
        print(f"\n=== {msg} ===", flush=True)

    def run(self, *args, check=True):
        """Run `python <args>` inside the venv. Returns True on success."""
        cmd = [self.py, *map(str, args)]
        if self.a.dry_run:
            print("  " + " ".join(f'"{c}"' if " " in c else c for c in ["python", *map(str, args)]))
            return True
        env = dict(self.env)
        if os.path.exists(self.profile):
            env["HW_PROFILE"] = self.profile
        rc = subprocess.call(cmd, cwd=REPO, env=env)
        if rc != 0 and check:
            sys.exit(f"FAILED (exit {rc}): python {' '.join(map(str, args))}")
        return rc == 0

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
        if not os.path.exists(self.py):
            subprocess.check_call([sys.executable, "-m", "venv", self.venv])
        self.run("-m", "pip", "install", "-q", "--upgrade", "pip")

        self.step("PyTorch for this machine")
        has_nvidia = shutil.which("nvidia-smi") is not None
        if IS_MAC:
            self.run("-m", "pip", "install", "-q", "torch")
        elif has_nvidia:
            ok = any(self.run("-m", "pip", "install", "-q", "torch", "--index-url",
                              f"https://download.pytorch.org/whl/{cu}", check=False) for cu in ("cu128", "cu126"))
            if not ok:
                sys.exit("Could not install CUDA PyTorch; install it from pytorch.org, then re-run setup.")
        else:
            self.run("-m", "pip", "install", "-q", "torch", "--index-url", "https://download.pytorch.org/whl/cpu")

        self.step("project packages")
        lock = self.p(REPO, "requirements-lock.txt")   # exact versions frozen on the project Mac
        if IS_MAC and os.path.exists(lock):
            print("installing the pinned versions from requirements-lock.txt")
            self.run("-m", "pip", "install", "-q", "-r", lock)
        else:
            self.run("-m", "pip", "install", "-q", "-r", self.p(REPO, "requirements.txt"))
        if IS_MAC and platform.machine() == "arm64":
            if not self.run("-m", "pip", "install", "-q", "mlx", "mlx-lm", check=False):
                print("note: MLX not installed; calibration will compare PyTorch settings only")
        if has_nvidia and not self.run("-m", "pip", "install", "-q", "bitsandbytes", check=False):
            print("note: bitsandbytes not installed; 8-bit AdamW unavailable")

        self.step("device check")
        self.run("-m", "train.device")
        print("\nSetup done. Next:\n"
              "  1. Hugging Face login (FLORES+ is gated; accept its terms first):  "
              f"{self.p(self.venv, 'Scripts' if IS_WIN else 'bin', 'hf')} auth login\n"
              "  2. Judge key, e.g.  export GEMINI_API_KEY=<key>   (Windows: $env:GEMINI_API_KEY=\"<key>\")\n"
              "  3. python run.py all --a1 <folder with train.txt, val.txt, test.txt>")

    def check(self):
        self.run("-m", "train.device")
        if os.path.exists(self.profile):
            print("\ncalibrated profile:", self.profile)
            print(open(self.profile).read())
        else:
            print("\nno calibrated profile yet (python run.py calibrate)")

    # ---- stage 1: data ---------------------------------------------------------------------------
    def stage1(self):
        a1 = os.path.abspath(os.path.expanduser(self.a.a1 or ""))
        if not self.a.a1:
            sys.exit("Pass --a1 <folder with the Assignment 1 train.txt, val.txt, test.txt>.")
        for s in ("train", "val", "test"):
            self.need(self.p(a1, f"{s}.txt"), "the A1 train_data folder must contain train.txt, val.txt and test.txt")
        d = self.data

        self.step("1/7 frozen evaluation prompts")
        if not self.done(self.p(REPO, "eval", "prompts.jsonl"), "eval prompts"):
            if not self.run("-m", "data_prep.build_eval_prompts", check=False):
                print("FLORES+ not available (not logged in, or terms not accepted): using OPUS-100 for translation")
                self.run("-m", "data_prep.build_eval_prompts", "--translation-source", "opus")
        self.step("2/7 Qwen tokenizer fertility")
        if not self.done(self.p(d, "reports", "fertility.json"), "fertility"):
            os.makedirs(self.p(d, "reports"), exist_ok=True)
            self.run("-m", "data_prep.measure_fertility", "--input", self.p(a1, "test.txt"),
                     "--train-file", self.p(a1, "train.txt"), "--output", self.p(d, "reports", "fertility.json"))
        self.step("3/7 Urdu corpus: near-dedup, leak removal, decontamination")
        if not self.done(self.p(d, "urdu", "prepare_stats.json"), "Urdu corpus"):
            self.run("-m", "data_prep.prepare_urdu", "--a1-dir", a1, "--out", self.p(d, "urdu"))
        self.step("4/7 English replay (FineWeb-Edu, streamed)")
        if not self.done(self.p(d, "english", "fetch_stats.json"), "English replay"):
            self.run("-m", "data_prep.fetch_english", "--out", self.p(d, "english"), "--target-tokens", ENGLISH_TOKENS)
        self.step("5/7 validation sets and CPT mixtures")
        if not self.done(self.p(d, "mixtures", "val_en", "dataset_info.json"), "validation sets"):
            self.run("-m", "data_prep.build_mixture", "--data-root", d, "--build-val")
        if not self.done(self.p(d, "mixtures", MAIN_MIX, "mixture_stats.json"), f"mixture {MAIN_MIX}"):
            self.run("-m", "data_prep.build_mixture", "--data-root", d, "--urdu-ratio", "0.75", "--total-tokens", MAIN_TOKENS)
        for r in ABL_RATIOS:
            name = f"u{r}_5M"
            if not self.done(self.p(d, "mixtures", name, "mixture_stats.json"), f"mixture {name}"):
                self.run("-m", "data_prep.build_mixture", "--data-root", d, "--urdu-ratio", str(r / 100),
                         "--total-tokens", ABL_TOKENS)
        self.step("6/7 bilingual SFT data (downloads ~2 GB)")
        if not self.done(self.p(d, "sft", "sft_stats.json"), "SFT data"):
            self.run("-m", "data_prep.build_sft", "--out", self.p(d, "sft"), "--a1-test", self.p(a1, "test.txt"))
        self.step("7/7 data checks")
        if not self.a.dry_run:
            os.makedirs(self.p(self.root, "eval"), exist_ok=True)
            shutil.copy(self.p(REPO, "eval", "prompts.jsonl"), self.p(self.root, "eval", "prompts.jsonl"))
        if not self.run("-m", "pytest", "-q", "tests/test_stage1.py", "--work", self.root, check=False):
            print("Some data checks failed (see above). Training can continue; review the failures first.")

    # ---- calibration -----------------------------------------------------------------------------
    def calibrate(self, force=True):
        self.need(self.p(self.data, "mixtures", MAIN_MIX, "mixture_stats.json"), "run stage1 first")
        if not force and self.done(self.profile, "hardware calibration"):
            return
        self.step("calibration: fastest batch size and engine on this machine (~10-20 min)")
        stages = ["cpt"] + (["sft"] if os.path.exists(self.p(self.data, "sft", "train.jsonl")) else [])
        self.run("-m", "train.calibrate", "--data-root", self.data, "--out", self.profile, "--stages", *stages,
                 "--set", f"train_dir=mixtures/{MAIN_MIX}")

    def engine(self):
        if self.a.lora:
            return "torch"
        if self.a.engine != "auto":
            return self.a.engine
        try:
            return json.load(open(self.profile)).get("cpt", {}).get("engine", "torch")
        except (OSError, ValueError):
            return "torch"

    def cpt(self, config, run_name, overrides):
        """One CPT run with the selected engine; an MLX failure falls back to PyTorch."""
        args = ["--config", config, "--data-root", self.data, "--runs-root", self.runs,
                "--set", f"run_name={run_name}", *overrides]
        lora = ["method=lora", "learning_rate=2.0e-4", "weight_decay=0.0"] if self.a.lora else []
        if self.engine() == "mlx":
            if self.run("-m", "train.cpt_mlx", *args, check=False):
                return
            failed = self.p(self.runs, run_name)
            if os.path.isdir(failed):
                shutil.move(failed, f"{failed}-mlx-failed-{int(time.time())}")
            print(f"MLX run failed; retrying {run_name} with PyTorch (MLX output kept as {run_name}-mlx-failed-*)")
            fallback = json.load(open(self.profile)).get("cpt", {}).get("torch_fallback", {})
            if "per_device_batch_size" in fallback:
                args += [f"per_device_batch_size={fallback['per_device_batch_size']}"]
        self.run("-m", "train.cpt", *args, *lora)

    # ---- stage 2: CPT ----------------------------------------------------------------------------
    def stage2(self):
        self.need(self.p(self.data, "mixtures", MAIN_MIX, "mixture_stats.json"), "run stage1 first")
        if not self.a.no_calibrate:
            self.calibrate(force=False)
        print(f"CPT engine: {self.engine()}")
        self.step("main CPT run: 75% Urdu, 30M tokens")
        self.cpt("configs/cpt_main.yaml", MAIN_RUN, [f"train_dir=mixtures/{MAIN_MIX}"])
        self.run("-m", "train.plot_curves", self.p(self.runs, MAIN_RUN), "--out", self.p(self.figs, "cpt_main.png"))
        for r in ABL_RATIOS:
            self.step(f"RQ1 ablation: {r}% Urdu, 5M tokens")
            self.cpt("configs/cpt_ablation.yaml", f"abl-u{r}", [f"train_dir=mixtures/u{r}_5M"])
        self.run("-m", "train.plot_curves", *[self.p(self.runs, f"abl-u{r}") for r in ABL_RATIOS],
                 "--out", self.p(self.figs, "rq1_curves.png"), "--rq1-table", self.p(self.figs, "rq1_table.md"))

    # ---- stage 3: SFT ----------------------------------------------------------------------------
    def stage3(self):
        self.need(self.p(self.data, "sft", "train.jsonl"), "run stage1 first")
        cpt_final = self.p(self.runs, MAIN_RUN, "final")
        self.need(self.p(cpt_final, "config.json"), "run stage2 first (main CPT run)")
        lora = ["method=lora", "learning_rate=1.0e-4"] if self.a.lora else []   # same for both RQ2 runs
        common = ["--data-root", self.data, "--runs-root", self.runs]
        self.step("SFT on the CPT model (final chat model)")
        self.run("-m", "train.sft", "--config", "configs/sft_on_cpt.yaml", *common,
                 "--set", f"model_name_or_path={cpt_final}", *lora)
        self.step("SFT on the base model (RQ2 control)")
        self.run("-m", "train.sft", "--config", "configs/sft_on_base.yaml", *common, *(["--set", *lora] if lora else []))
        self.run("-m", "train.plot_curves", self.p(self.runs, "sft-on-cpt"), self.p(self.runs, "sft-on-base"),
                 "--out", self.p(self.figs, "sft_curves.png"))

    # ---- stage 4: evaluation ---------------------------------------------------------------------
    def stage4(self):
        R, runs = self.results, self.runs
        self.need(self.p(REPO, "eval", "prompts.jsonl"), "run stage1 first")
        for m in (MAIN_RUN, "sft-on-cpt", "sft-on-base"):
            self.need(self.p(runs, m, "final", "config.json"), "run stages 2 and 3 first")
        models = {"base": "Qwen/Qwen2.5-0.5B", "instruct": "Qwen/Qwen2.5-0.5B-Instruct",
                  "cpt": self.p(runs, MAIN_RUN, "final"), "sft-on-cpt": self.p(runs, "sft-on-cpt", "final"),
                  "sft-on-base": self.p(runs, "sft-on-base", "final")}
        rq1 = [f"abl-u{r}" for r in ABL_RATIOS if os.path.exists(self.p(runs, f"abl-u{r}", "final", "config.json"))]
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
        judge_ok = self.judge(gens)

        self.step("tables, figures, RQ1/RQ2, failure candidates")
        self.run("-m", "eval.aggregate", "--results", R, "--models", "sft-on-cpt", "sft-on-base", "instruct", "base",
                 "cpt", "--rq2", "sft-on-cpt", "sft-on-base", "--rq1-base", "base",
                 *(["--rq1-models", *rq1] if rq1 else []))
        print(f"\nResults: {self.p(R, 'report_tables.md')}   figures: {self.p(R, 'figs')}, {self.figs}")
        if not judge_ok:
            print("Judge results incomplete: re-run `python run.py stage4` to continue (cached work is skipped).")
        print("Next (manual):\n"
              f"  1. Fill in {self.p(R, 'judge', 'spot_check.md')} and annotate {self.p(R, 'failure_candidates.md')}\n"
              "  2. Hub upload (refreshes the model cards with these results): python run.py publish --hf-user <name>\n"
              "  3. Demo: python run.py demo")

    def judge(self, gens):
        keys = [("GEMINI_API_KEY", ["--backend", "gemini", "--rpm", "8", "--workers", "1"]),
                ("GROQ_API_KEY", ["--backend", "groq", "--rpm", "25", "--workers", "2"]),
                ("OPENAI_API_KEY", ["--backend", "openai"]),
                ("ANTHROPIC_API_KEY", ["--backend", "anthropic"])]
        backend = next((b for k, b in keys if os.environ.get(k)), None)
        if backend is None and self.a.dry_run:
            backend = keys[0][1]
        if backend is None:
            print("No judge key set (GEMINI_API_KEY is free at aistudio.google.com). Set it and re-run stage4.")
            return False
        io = ["--gens", gens, "--out", self.p(self.results, "judge")]
        ok = self.run("-m", "eval.judge", "pointwise", *backend, "--models", "sft-on-cpt", "sft-on-base", "instruct",
                      "base", "cpt", *io, check=False)
        ok = self.run("-m", "eval.judge", "pairwise", *backend, "--pair", "sft-on-cpt:instruct",
                      "--pair", "sft-on-cpt:sft-on-base", *io, check=False) and ok
        if ok:
            self.run("-m", "eval.judge", "spotcheck", "--n", "15", *io)
        else:
            print("Judge stopped early (most likely the free daily quota). Finished judgements are cached.")
        return ok

    def publish(self):
        """Upload the three deliverable models with generated model cards (private unless --public)."""
        if not self.a.hf_user:
            sys.exit("Pass --hf-user <your Hugging Face username or organization>.")
        models = [(MAIN_RUN, "qwen2.5-0.5b-urdu-cpt", "cpt"), ("sft-on-cpt", "qwen2.5-0.5b-urdu-chat", "sft"),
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
        self.need(self.p(model, "config.json") if os.path.isdir(model) else model, "train the chat model first")
        self.run(self.p(REPO, "demo", "app.py"), "--model", model, *(["--share"] if self.a.share else []))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["setup", "check", "all", "stage1", "calibrate", "stage2", "stage3", "stage4",
                                        "demo", "publish"])
    ap.add_argument("--a1", help="folder with the Assignment 1 train.txt, val.txt, test.txt (stage1)")
    ap.add_argument("--root", default=os.path.join(REPO, "work"), help="output folder (default: <repo>/work)")
    ap.add_argument("--engine", choices=["auto", "torch", "mlx"], default="auto",
                    help="CPT engine (auto: whatever calibration chose)")
    ap.add_argument("--lora", action="store_true", help="LoRA instead of full fine-tuning (CPT and both SFT runs)")
    ap.add_argument("--no-calibrate", action="store_true", help="stage2: skip calibration, use per-device defaults")
    ap.add_argument("--model", help="demo: model folder or Hub id")
    ap.add_argument("--share", action="store_true", help="demo: temporary public link")
    ap.add_argument("--hf-user", help="publish: Hugging Face username or organization")
    ap.add_argument("--public", action="store_true", help="publish: make the Hub repos public (default private)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    a = ap.parse_args()

    pl = Pipeline(a)
    os.chdir(REPO)
    if a.command == "setup":
        return pl.setup()
    if not a.dry_run and not os.path.exists(pl.py):
        sys.exit("Run `python run.py setup` first.")
    os.makedirs(pl.figs, exist_ok=True)
    t0 = time.time()
    if a.command == "check":
        return pl.check()
    if a.command == "demo":
        return pl.demo()
    if a.command == "publish":
        return pl.publish()
    if a.command == "calibrate":
        return pl.calibrate(force=True)
    for stage in ("stage1", "stage2", "stage3", "stage4"):
        if a.command in ("all", stage):
            getattr(pl, stage)()
    print(f"\nFinished '{a.command}' in {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    main()
