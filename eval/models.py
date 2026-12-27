"""Shared helpers for Stage 4: model specs, loading, prompt files."""
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_specs(specs):
    """['name=path_or_hub_id', ...] -> {name: path}. A bare path uses its folder name."""
    out = {}
    for s in specs or []:
        name, sep, path = s.partition("=")
        if not sep:
            path = name
            name = os.path.basename(os.path.normpath(path.rstrip("/").replace("/final", ""))) or path
        out[name] = path
    return out


def device_and_dtype():
    if torch.cuda.is_available():
        return "cuda", (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    return "cpu", torch.float32


def load(path, padding_side="right"):
    device, dtype = device_and_dtype()
    tok = AutoTokenizer.from_pretrained(path, padding_side=padding_side)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, attn_implementation="sdpa")
    model.to(device).eval()
    return model, tok
