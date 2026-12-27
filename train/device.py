"""Hardware detection and per-device defaults, shared by training, evaluation and the demo.

One place decides how the code runs on the machine at hand:

    kind   training precision           optimizer               dataloader workers
    cuda   bf16 (Ampere+) / fp16        fused AdamW (8-bit < 12 GB)  2
    mps    fp32 (M1/M2 lack fast bf16)  AdamW                    0
    cpu    fp32                         AdamW                    0

Config keys set to `auto` (precision, optim, per_device_batch_size, dataloader_num_workers)
are filled from, in order: the calibrated hardware profile (train.calibrate, file named by
--profile or $HW_PROFILE), then the table above. Explicit values in the config always win.
"""
import json
import os
import platform
import sys

# Must be set before torch initialises MPS: ops without a Metal kernel fall back to the CPU
# instead of stopping the run.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402

AUTO_KEYS = ("precision", "optim", "per_device_batch_size", "dataloader_num_workers")


def kind():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def describe():
    """Name, memory and capabilities of the active device (for summaries and the profile)."""
    k = kind()
    info = {"kind": k, "torch": torch.__version__, "platform": platform.platform()}
    if k == "cuda":
        p = torch.cuda.get_device_properties(0)
        info.update(name=p.name, memory_gb=round(p.total_memory / 1e9, 1), bf16=torch.cuda.is_bf16_supported(),
                    count=torch.cuda.device_count())
    elif k == "mps":
        info.update(name=_apple_chip(), memory_gb=_system_memory_gb(), bf16=False, count=1)
    else:
        info.update(name=platform.processor() or platform.machine(), memory_gb=_system_memory_gb(), bf16=False,
                    count=1)
    return info


def name():
    d = describe()
    return f"{d['kind']}:{d['name']}"


def _apple_chip():
    try:
        import subprocess
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "Apple silicon"
    except Exception:
        return "Apple silicon"


def _system_memory_gb():
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
        import ctypes

        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MemStatus()
        m.dwLength = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.ullTotalPhys / 1e9, 1)
    except Exception:
        return None


# ---- defaults ------------------------------------------------------------------------------------

def default_batch_size(stage, k=None, memory_gb=None):
    """Per-device batch before calibration. stage: 'cpt' (1,024-token blocks) or 'sft' (<=1,536 tokens)."""
    k = k or kind()
    if memory_gb is None:
        memory_gb = describe().get("memory_gb") or 0
    if k == "cuda":
        table = [(40, 16), (20, 8), (14, 4), (10, 2), (0, 1)]
    elif k == "mps":   # unified memory is shared with the OS: be conservative
        table = [(60, 8), (30, 4), (14, 2), (0, 1)]
    else:
        return 2
    return next(b for m, b in table if memory_gb >= m)


def default_optim(k=None, memory_gb=None):
    k = k or kind()
    if k != "cuda":
        return "adamw_torch"
    if memory_gb is None:
        memory_gb = describe().get("memory_gb") or 0
    if memory_gb < 12 and _has_bitsandbytes():
        return "adamw_bnb_8bit"   # saves ~3 GB of optimizer state on small GPUs
    return "adamw_torch_fused"


def default_precision(k=None):
    k = k or kind()
    if k == "cuda":
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return "fp32"


def default_workers(k=None):
    return 2 if (k or kind()) == "cuda" else 0


def _has_bitsandbytes():
    try:
        import bitsandbytes  # noqa: F401
        return True
    except Exception:
        return False


# ---- profile + config resolution -----------------------------------------------------------------

def _matching_profile(profile: dict, current: dict) -> dict:
    """A batch size measured on another chip or memory tier may exhaust this one."""
    previous = profile.get("device", {})
    for key in ("kind", "name", "memory_gb", "count"):
        if previous.get(key) is not None and previous[key] != current.get(key):
            print(f"warning: hardware profile {key} differs from this machine; ignoring it", file=sys.stderr)
            return {}
    return profile


def load_profile(path=None):
    path = path or os.environ.get("HW_PROFILE")
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return _matching_profile(json.load(f), describe())
    return {}


def resolve(cfg, stage, profile=None):
    """Fill `auto` (or missing) hardware keys in cfg. Returns (cfg, sources) where sources says
    where each value came from: config, profile or default."""
    current = describe()
    profile = load_profile() if profile is None else _matching_profile(profile, current)
    k = current["kind"]
    prof = profile.get(stage, {})
    mem = current.get("memory_gb")
    defaults = {"precision": default_precision(k), "optim": default_optim(k, mem),
                "per_device_batch_size": default_batch_size(stage, k, mem), "dataloader_num_workers": default_workers(k)}
    out, sources = dict(cfg), {}
    for key in AUTO_KEYS:
        if out.get(key, "auto") != "auto":
            sources[key] = "config"
        elif key in prof:
            out[key], sources[key] = prof[key], "profile"
        else:
            out[key], sources[key] = defaults[key], "default"
    if k == "mps" and out["precision"] in ("bf16", "fp16"):
        print(f"note: precision={out['precision']} on MPS is experimental; fp32 is the tested setting")
    if out["optim"] == "adamw_bnb_8bit" and (k != "cuda" or not _has_bitsandbytes()):
        print("note: adamw_bnb_8bit needs CUDA + bitsandbytes; using adamw_torch")
        out["optim"] = "adamw_torch"
    if out["optim"] == "adamw_torch_fused" and k != "cuda":
        out["optim"] = "adamw_torch"
    return out, sources


def precision_flags(setting):
    """(bf16, fp16) for TrainingArguments from a resolved precision setting."""
    if setting == "auto":
        setting = default_precision()
    return setting == "bf16", setting == "fp16"


def inference_dtype(k=None):
    k = k or kind()
    if k == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if k == "mps":
        return torch.float16   # fp16 inference is fast and stable on Apple GPUs
    return torch.float32


def torch_device(k=None):
    return {"cuda": "cuda", "mps": "mps", "cpu": "cpu"}[k or kind()]


# ---- memory --------------------------------------------------------------------------------------

def empty_cache():
    k = kind()
    if k == "cuda":
        torch.cuda.empty_cache()
    elif k == "mps":
        torch.mps.empty_cache()


def peak_memory_gb():
    k = kind()
    if k == "cuda":
        return round(torch.cuda.max_memory_allocated() / 1e9, 2)
    if k == "mps":
        try:
            return round(torch.mps.driver_allocated_memory() / 1e9, 2)   # current, not peak (no MPS peak API)
        except Exception:
            return None
    return None


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--cpt-engine":
        profile = load_profile(sys.argv[2])
        print(profile.get("cpt", {}).get("engine", "torch"))
        sys.exit(0)
    info = describe()
    print(json.dumps(info, indent=2))
    for stage in ("cpt", "sft"):
        cfg, src = resolve({}, stage)
        print(stage, {k: f"{cfg[k]} ({src[k]})" for k in AUTO_KEYS})
