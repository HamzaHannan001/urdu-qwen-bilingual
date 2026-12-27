<#
Fast local pipeline for a laptop GPU (settings chosen for an RTX 4070 Laptop, 8 GB VRAM).

  .\run_local.ps1 -Stage setup                         # once: venv, CUDA PyTorch, packages, GPU check
  .\run_local.ps1 -A1 D:\data\train_data               # everything: stage 1 -> 4
  .\run_local.ps1 -A1 D:\data\train_data -Stage stage1 # or one stage at a time: stage1 | stage2 | stage3 | stage4

Re-run the same command after any interruption: finished steps are skipped and training resumes
from its last checkpoint. Outputs go to <repo>\work unless -Root is given.

Reduced "fast plan" budgets (state them in the report):
  main CPT    30M tokens, 75% Urdu                         (plan: 100M)
  RQ1         4 ratios (50/75/90/100% Urdu) x 5M tokens    (plan: 6 x 25M)
  SFT         15,000 conversations, 1 epoch, both RQ2 runs identical (plan: 40-60k, 2 epochs)
  perplexity  200k tokens per dataset                      (full-plan default: 400k)
8 GB VRAM settings: 1 sequence per device step (gradient accumulation keeps the global batch),
8-bit AdamW (bitsandbytes), bf16, gradient checkpointing. If training still runs out of memory,
add -Lora (LoRA instead of full fine-tuning; faster, adapts less).
#>
param(
    [string]$A1 = "",
    [string]$Root = "",
    [ValidateSet("all", "setup", "stage1", "stage2", "stage3", "stage4")]
    [string]$Stage = "all",
    [switch]$Lora,
    [switch]$DryRun,
    [string]$TorchCuda = "cu128"
)
# "Continue": Python writes progress bars to stderr, which "Stop" would treat as fatal on PowerShell 5.1.
# Failures are caught by exit codes (Invoke-Py) and explicit throws instead.
$ErrorActionPreference = "Continue"
$Repo = $PSScriptRoot
if (-not $Root) { $Root = Join-Path $Repo "work" }
$Data = Join-Path $Root "data"
$Runs = Join-Path $Root "runs"
$Results = Join-Path $Root "results"
$Figs = Join-Path $Root "figures"
$Venv = Join-Path $Repo ".venv"
$Py = Join-Path $Venv "Scripts\python.exe"

# ---- budgets ----------------------------------------------------------------------------------
$MainTokens = "30e6"; $MainName = "u75_30M"; $MainRun = "cpt-u75-30M"
$AblTokens = "5e6"; $AblRatios = @(50, 75, 90, 100)
$EnglishTokens = "12e6"          # enough English for the largest English share (7.5M in the main mix)

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HOME = Join-Path $Root "hf_cache"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:TOKENIZERS_PARALLELISM = "false"

function Write-Step([string]$msg) {
    Write-Host ""
    Write-Host ("=== " + $msg + " ===") -ForegroundColor Cyan
}

function Invoke-Py([string[]]$PyArgs) {
    if ($DryRun) { Write-Host ("  python " + ($PyArgs -join " ")) -ForegroundColor DarkYellow; return }
    & $Py @PyArgs
    if ($LASTEXITCODE -ne 0) { throw ("FAILED (exit $LASTEXITCODE): python " + ($PyArgs -join " ")) }
}

function Test-Done([string]$path, [string]$what) {
    if ($DryRun) { return $false }
    if (Test-Path $path) { Write-Host ("skip (done): " + $what) -ForegroundColor DarkGray; return $true }
    return $false
}

function Assert-Path([string]$path, [string]$hint) {
    if ($DryRun) { return }
    if (-not (Test-Path $path)) { throw ("Missing: $path`n  -> $hint") }
}

# ---- setup --------------------------------------------------------------------------------------
function Invoke-Setup {
    Write-Step "Python virtual environment"
    if (-not (Test-Path $Py)) {
        $made = $false
        if (Get-Command py -ErrorAction SilentlyContinue) {
            foreach ($v in @("3.12", "3.11")) {
                & py "-$v" -m venv $Venv
                if ($LASTEXITCODE -eq 0 -and (Test-Path $Py)) { $made = $true; break }
            }
        }
        if (-not $made -and (Get-Command python -ErrorAction SilentlyContinue)) { & python -m venv $Venv }
        if (-not (Test-Path $Py)) { throw "Could not create a venv. Install Python 3.12 from python.org (tick 'Add python.exe to PATH'), then re-run." }
    }
    Invoke-Py @("-m", "pip", "install", "-q", "--upgrade", "pip")

    Write-Step "PyTorch with CUDA"
    & $Py -c "import torch,sys; sys.exit(0 if torch.version.cuda else 1)"
    if ($LASTEXITCODE -ne 0) {               # not installed yet, or a CPU-only build
        $installed = $false
        foreach ($cu in @($TorchCuda, "cu130", "cu126")) {   # first CUDA build that has a wheel for this Python
            & $Py -m pip install -q --force-reinstall torch --index-url "https://download.pytorch.org/whl/$cu"
            if ($LASTEXITCODE -eq 0) { $installed = $true; break }
        }
        if (-not $installed) { throw "Could not install CUDA PyTorch. Check the internet connection, or install it from pytorch.org." }
    }
    & $Py -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
    if ($LASTEXITCODE -ne 0) { throw "PyTorch cannot see the GPU. Update the NVIDIA driver (nvidia.com/drivers), then re-run -Stage setup." }

    Write-Step "Project packages"
    Invoke-Py @("-m", "pip", "install", "-q", "-r", (Join-Path $Repo "requirements.txt"), "bitsandbytes")

    Write-Step "Check"
    Invoke-Py @("-c", @"
import torch, bitsandbytes, transformers, datasets
p = torch.cuda.get_device_properties(0)
print(f'GPU {p.name}  {p.total_memory/1e9:.1f} GB  bf16={torch.cuda.is_bf16_supported()}')
print('torch', torch.__version__, '| transformers', transformers.__version__, '| datasets', datasets.__version__, '| bitsandbytes', bitsandbytes.__version__)
"@)
    Write-Host ""
    Write-Host "Setup done. Before Stage 1, log in to Hugging Face once (FLORES+ is gated; accept its terms first):" -ForegroundColor Green
    Write-Host "  $Venv\Scripts\hf.exe auth login      (or: huggingface-cli login)"
}

# ---- stage 1: data ------------------------------------------------------------------------------
function Invoke-Stage1 {
    if (-not $A1) { throw "Pass -A1 <folder with train.txt, val.txt, test.txt> (your Assignment 1 train_data)." }
    foreach ($s in @("train", "val", "test")) { Assert-Path (Join-Path $A1 "$s.txt") "the A1 train_data folder must contain train.txt, val.txt and test.txt" }

    Write-Step "1/7 frozen evaluation prompts"
    if (-not (Test-Done "eval\prompts.jsonl" "eval prompts")) {
        if ($DryRun) { Invoke-Py @("-m", "data_prep.build_eval_prompts") } else { & $Py -m data_prep.build_eval_prompts }
        if (-not $DryRun -and $LASTEXITCODE -ne 0) {
            Write-Host "FLORES+ not available (not logged in / terms not accepted): using OPUS for translation prompts" -ForegroundColor Yellow
            Invoke-Py @("-m", "data_prep.build_eval_prompts", "--translation-source", "opus")
        }
    }
    Write-Step "2/7 Qwen tokenizer fertility"
    if (-not (Test-Done "$Data\reports\fertility.json" "fertility")) {
        New-Item -ItemType Directory -Force "$Data\reports" | Out-Null
        Invoke-Py @("-m", "data_prep.measure_fertility", "--input", "$A1\test.txt", "--train-file", "$A1\train.txt", "--output", "$Data\reports\fertility.json")
    }
    Write-Step "3/7 Urdu corpus: near-dedup, leak removal, decontamination"
    if (-not (Test-Done "$Data\urdu\prepare_stats.json" "Urdu corpus")) {
        Invoke-Py @("-m", "data_prep.prepare_urdu", "--a1-dir", $A1, "--out", "$Data\urdu")
    }
    Write-Step "4/7 English replay (FineWeb-Edu, streamed)"
    if (-not (Test-Done "$Data\english\fetch_stats.json" "English replay")) {
        Invoke-Py @("-m", "data_prep.fetch_english", "--out", "$Data\english", "--target-tokens", $EnglishTokens)
    }
    Write-Step "5/7 validation sets and CPT mixtures"
    if (-not (Test-Done "$Data\mixtures\val_en\dataset_info.json" "val sets")) {
        Invoke-Py @("-m", "data_prep.build_mixture", "--data-root", $Data, "--build-val")
    }
    if (-not (Test-Done "$Data\mixtures\$MainName\mixture_stats.json" "mixture $MainName")) {
        Invoke-Py @("-m", "data_prep.build_mixture", "--data-root", $Data, "--urdu-ratio", "0.75", "--total-tokens", $MainTokens)
    }
    foreach ($r in $AblRatios) {
        $name = "u${r}_5M"
        if (-not (Test-Done "$Data\mixtures\$name\mixture_stats.json" "mixture $name")) {
            Invoke-Py @("-m", "data_prep.build_mixture", "--data-root", $Data, "--urdu-ratio", ([double]$r / 100).ToString([cultureinfo]::InvariantCulture), "--total-tokens", $AblTokens)
        }
    }
    Write-Step "6/7 bilingual SFT data (downloads ~2 GB)"
    if (-not (Test-Done "$Data\sft\sft_stats.json" "SFT data")) {
        Invoke-Py @("-m", "data_prep.build_sft", "--out", "$Data\sft", "--a1-test", "$A1\test.txt")
    }
    Write-Step "7/7 data checks"
    New-Item -ItemType Directory -Force "$Root\eval" | Out-Null
    if ($DryRun) { Invoke-Py @("-m", "pytest", "-q", "tests/test_stage1.py", "--work", $Root); return }
    Copy-Item "eval\prompts.jsonl" "$Root\eval\prompts.jsonl" -Force
    & $Py -m pytest -q tests/test_stage1.py --work $Root
    if ($LASTEXITCODE -ne 0) { Write-Host "Some data checks failed (see above). Training can continue; send the output if unsure." -ForegroundColor Yellow }
}

# ---- stage 2: CPT -------------------------------------------------------------------------------
function Get-CptMem {
    $m = @("per_device_batch_size=1", "optim=adamw_bnb_8bit", "dataloader_num_workers=0", "eval_max_blocks=100")
    if ($Lora) { $m += @("method=lora", "learning_rate=2.0e-4", "weight_decay=0.0") }
    return $m
}

function Invoke-Stage2 {
    Assert-Path "$Data\mixtures\$MainName\mixture_stats.json" "run Stage 1 first"
    $mem = Get-CptMem
    Write-Step "benchmark: speed and memory (20 steps, ~5 min)"
    if (-not (Test-Done "$Root\bench\$MainRun-benchmark\cpt_summary.json" "benchmark")) {
        Invoke-Py (@("-m", "train.cpt", "--config", "configs/cpt_main.yaml", "--data-root", $Data, "--runs-root", "$Root\bench",
                "--benchmark", "20", "--set", "run_name=$MainRun", "train_dir=mixtures/$MainName") + $mem)
    }
    Write-Step "main CPT run: 75% Urdu, 30M tokens"
    Invoke-Py (@("-m", "train.cpt", "--config", "configs/cpt_main.yaml", "--data-root", $Data, "--runs-root", $Runs,
            "--set", "run_name=$MainRun", "train_dir=mixtures/$MainName") + $mem)
    Invoke-Py @("-m", "train.plot_curves", "$Runs\$MainRun", "--out", "$Figs\cpt_main.png")

    foreach ($r in $AblRatios) {
        Write-Step "RQ1 ablation: $r% Urdu, 5M tokens"
        Invoke-Py (@("-m", "train.cpt", "--config", "configs/cpt_ablation.yaml", "--data-root", $Data, "--runs-root", $Runs,
                "--set", "run_name=abl-u$r", "train_dir=mixtures/u${r}_5M", "tokens_per_step=65536",
                "eval_steps=20", "save_steps=40") + $mem)
    }
    $abl = $AblRatios | ForEach-Object { "$Runs\abl-u$_" }
    Invoke-Py (@("-m", "train.plot_curves") + $abl + @("--out", "$Figs\rq1_curves.png", "--rq1-table", "$Figs\rq1_table.md"))
}

# ---- stage 3: SFT -------------------------------------------------------------------------------
function Invoke-Stage3 {
    Assert-Path "$Data\sft\train.jsonl" "run Stage 1 first"
    Assert-Path "$Runs\$MainRun\final\config.json" "run Stage 2 first (main CPT run)"
    # identical for both runs (RQ2 fairness); only the starting model and run name differ
    $common = @("per_device_batch_size=1", "optim=adamw_bnb_8bit", "dataloader_num_workers=0", "num_proc=1",
        "num_train_epochs=1", "max_train_examples=15000", "eval_max_examples=200", "eval_steps=50", "save_steps=100")
    if ($Lora) { $common += @("method=lora", "learning_rate=1.0e-4") }
    Write-Step "SFT on the CPT model (final chat model)"
    Invoke-Py (@("-m", "train.sft", "--config", "configs/sft_on_cpt.yaml", "--data-root", $Data, "--runs-root", $Runs,
            "--set", "model_name_or_path=$Runs\$MainRun\final") + $common)
    Write-Step "SFT on the base model (RQ2 control)"
    Invoke-Py (@("-m", "train.sft", "--config", "configs/sft_on_base.yaml", "--data-root", $Data, "--runs-root", $Runs, "--set") + $common)
    Invoke-Py @("-m", "train.plot_curves", "$Runs\sft-on-cpt", "$Runs\sft-on-base", "--out", "$Figs\sft_curves.png")
}

# ---- stage 4: evaluation ------------------------------------------------------------------------
function Invoke-Stage4 {
    Assert-Path "eval\prompts.jsonl" "run Stage 1 first"
    foreach ($m in @("$Runs\$MainRun", "$Runs\sft-on-cpt", "$Runs\sft-on-base")) { Assert-Path "$m\final\config.json" "run Stages 2 and 3 first" }
    $models = [ordered]@{ "base" = "Qwen/Qwen2.5-0.5B"; "instruct" = "Qwen/Qwen2.5-0.5B-Instruct"; "cpt" = "$Runs\$MainRun\final";
        "sft-on-cpt" = "$Runs\sft-on-cpt\final"; "sft-on-base" = "$Runs\sft-on-base\final" }
    foreach ($r in $AblRatios) { if (Test-Path "$Runs\abl-u$r\final\config.json") { $models["abl-u$r"] = "$Runs\abl-u$r\final" } }

    Write-Step "perplexity (Urdu test, English held-out, wikitext-103)"
    $ppl = @("-m", "eval.perplexity", "--max-tokens", "200000", "--out", "$Results\ppl",
        "--dataset", "ur=$Data\urdu\test.jsonl.gz", "--dataset", "en_fineweb=$Data\english\heldout.jsonl.gz", "--dataset", "en_wikitext=hf:wikitext")
    foreach ($k in $models.Keys) { $ppl += @("--model", "$k=$($models[$k])") }
    Invoke-Py $ppl

    Write-Step "generations on the 60 frozen prompts"
    Invoke-Py @("-m", "eval.generate", "--out", "$Results\generations", "--model", "sft-on-cpt=$($models['sft-on-cpt'])",
        "--model", "sft-on-base=$($models['sft-on-base'])", "--model", "instruct=$($models['instruct'])")
    Invoke-Py @("-m", "eval.generate", "--out", "$Results\generations", "--mode", "fewshot", "--model", "base=$($models['base'])", "--model", "cpt=$($models['cpt'])")
    Invoke-Py @("-m", "eval.auto_metrics", "--gens", "$Results\generations", "--out", "$Results\auto_metrics.json")

    Write-Step "LLM judge"
    $judge = $null
    if ($env:GEMINI_API_KEY) { $judge = @("--backend", "gemini", "--rpm", "8", "--workers", "1") }
    elseif ($env:GROQ_API_KEY) { $judge = @("--backend", "groq", "--rpm", "25", "--workers", "2") }
    elseif ($env:OPENAI_API_KEY) { $judge = @("--backend", "openai", "--judge-model", "gpt-4.1") }
    elseif ($env:ANTHROPIC_API_KEY) { $judge = @("--backend", "anthropic") }
    $judgeOk = $false
    if ($DryRun -and -not $judge) { $judge = @("--backend", "gemini", "--rpm", "8", "--workers", "1") }
    if (-not $judge) {
        Write-Host 'No judge key set. In this window run:  $env:GEMINI_API_KEY = "<your key>"  then re-run -Stage stage4' -ForegroundColor Yellow
    }
    else {
        $gens = @("--gens", "$Results\generations", "--out", "$Results\judge")
        if ($DryRun) {
            Invoke-Py (@("-m", "eval.judge", "pointwise") + $judge + @("--models", "sft-on-cpt", "sft-on-base", "instruct", "base", "cpt") + $gens)
            Invoke-Py (@("-m", "eval.judge", "pairwise") + $judge + @("--pair", "sft-on-cpt:instruct", "--pair", "sft-on-cpt:sft-on-base") + $gens)
            Invoke-Py (@("-m", "eval.judge", "spotcheck", "--n", "15") + $gens)
            $judge = $null
        }
    }
    if ($judge) {
        & $Py -m eval.judge pointwise @judge --models sft-on-cpt sft-on-base instruct base cpt @gens
        $p1 = $LASTEXITCODE
        & $Py -m eval.judge pairwise @judge --pair sft-on-cpt:instruct --pair sft-on-cpt:sft-on-base @gens
        $p2 = $LASTEXITCODE
        if ($p1 -eq 0 -and $p2 -eq 0) {
            $judgeOk = $true
            Invoke-Py (@("-m", "eval.judge", "spotcheck", "--n", "15") + $gens)
        }
        else {
            Write-Host "Judge stopped early (most likely the free daily quota). Finished judgements are saved; re-run -Stage stage4 later to continue." -ForegroundColor Yellow
        }
    }

    Write-Step "tables, figures, RQ1/RQ2, failure candidates"
    $rq1 = @(); foreach ($r in $AblRatios) { if ($models.Contains("abl-u$r")) { $rq1 += "abl-u$r" } }
    $agg = @("-m", "eval.aggregate", "--results", $Results, "--models", "sft-on-cpt", "sft-on-base", "instruct", "base", "cpt",
        "--rq2", "sft-on-cpt", "sft-on-base", "--rq1-base", "base")
    if ($rq1.Count -gt 0) { $agg += @("--rq1-models") + $rq1 }
    Invoke-Py $agg

    Write-Host ""
    Write-Host "Results: $Results\report_tables.md   figures: $Results\figs, $Figs" -ForegroundColor Green
    if (-not $judgeOk) { Write-Host "Judge results incomplete: re-run -Stage stage4 to continue (cached work is skipped)." -ForegroundColor Yellow }
    Write-Host "Next (manual):"
    Write-Host "  1. Fill in $Results\judge\spot_check.md and annotate $Results\failure_candidates.md"
    Write-Host "  2. Hub upload:  $Py -m train.push_model --run $Runs\sft-on-cpt --repo <hf-user>/qwen2.5-0.5b-urdu-chat --kind sft --results $Results"
    Write-Host "                  (same for $Runs\$MainRun --kind cpt and $Runs\sft-on-base --kind sft)"
    Write-Host "  3. Demo:        $Py demo\app.py --model $Runs\sft-on-cpt\final"
}

# ---- main ---------------------------------------------------------------------------------------
Set-Location $Repo
if ($Stage -eq "setup") { Invoke-Setup; exit 0 }
if (-not $DryRun -and -not (Test-Path $Py)) { throw "Run  .\run_local.ps1 -Stage setup  first." }
New-Item -ItemType Directory -Force $Root, $Figs | Out-Null
$t0 = Get-Date
if ($Stage -in @("all", "stage1")) { Invoke-Stage1 }
if ($Stage -in @("all", "stage2")) { Invoke-Stage2 }
if ($Stage -in @("all", "stage3")) { Invoke-Stage3 }
if ($Stage -in @("all", "stage4")) { Invoke-Stage4 }
Write-Host ("`nFinished '$Stage' in {0:N1} h" -f ((Get-Date) - $t0).TotalHours) -ForegroundColor Green
