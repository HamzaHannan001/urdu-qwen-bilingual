"""YAML configs with `base:` inheritance and `--set key=value` overrides."""
import os

import yaml


def _merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path, overrides=()):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        base = load_config(os.path.join(os.path.dirname(path), cfg.pop("base")))
        cfg = _merge(base, cfg)
    for item in overrides:
        key, _, value = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = _coerce(yaml.safe_load(value))
    return _coerce_tree(cfg)


def _coerce(v):
    """YAML 1.1 reads '1e-4' (no dot) as a string; turn numeric strings into numbers."""
    if isinstance(v, str):
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return v
    return v


def _coerce_tree(node):
    if isinstance(node, dict):
        return {k: _coerce_tree(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_coerce_tree(v) for v in node]
    return _coerce(node)


def precision_flags(setting="auto"):
    """Return (bf16, fp16) for TrainingArguments."""
    import torch
    if setting == "bf16":
        return True, False
    if setting == "fp16":
        return False, True
    if setting in ("fp32", "no"):
        return False, False
    if torch.cuda.is_available():
        return (True, False) if torch.cuda.is_bf16_supported() else (False, True)
    return False, False
