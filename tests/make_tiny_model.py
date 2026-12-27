"""Save a tiny randomly initialised Qwen2 model (real Qwen tokenizer) for CPU tests."""
import argparse

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B")
    cfg.update(dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, max_window_layers=2))
    if getattr(cfg, "layer_types", None):  # newer transformers keep one entry per layer
        cfg.layer_types = cfg.layer_types[:cfg.num_hidden_layers]
    model = AutoModelForCausalLM.from_config(cfg)
    model.save_pretrained(a.out)
    AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B").save_pretrained(a.out)
    print("tiny model params:", sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    main()
