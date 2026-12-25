# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 12: Parameters and model size
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 12 in the sidebar)
# Run locally: python 01_llm_basics/01_09_parameters_and_model_size.py   (needs only NumPy: pip install -r requirements.txt)
def gpt_params(d, n_layers, vocab):
    per_block = 12 * d * d            # attention (4d²) + MLP (8d²), ignoring small biases/norms
    return n_layers * per_block + vocab * d

configs = {
    "GPT-2 small": dict(d=768,   n_layers=12, vocab=50257),
    "GPT-2 XL":    dict(d=1600,  n_layers=48, vocab=50257),
    "7B class":    dict(d=4096,  n_layers=32, vocab=32000),
    "GPT-3":       dict(d=12288, n_layers=96, vocab=50257),
}

def fmt(n):
    for unit, size in [("B", 1e9), ("M", 1e6), ("K", 1e3)]:
        if n >= size:
            return f"{n / size:.1f}{unit}"
    return str(n)

bytes_per = {"float32": 4, "bfloat16": 2, "int8": 1, "4-bit": 0.5}
print(f"{'model':12} {'params':>8} | " + " | ".join(f"{k:>8}" for k in bytes_per))
for name, cfg in configs.items():
    p = gpt_params(**cfg)
    mem = " | ".join(f"{p * b / 1e9:7.1f}G" for b in bytes_per.values())
    print(f"{name:12} {fmt(p):>8} | {mem}")

# Training memory rule of thumb (mixed precision + Adam): about 16 bytes per parameter
p7 = gpt_params(**configs["7B class"])
print(f"\nFull fine-tuning a 7B model needs roughly {p7 * 16 / 1e9:.0f} GB before activations.")
print(f"Inference in bfloat16 needs about {p7 * 2 / 1e9:.0f} GB.")


# ----------------------------------------------------------------------
# REAL-WORLD VERSION (run in Google Colab or with requirements-hf.txt installed)
# # Real-world version: count a real model's parameters
# pip install "transformers<5" torch
# from transformers import AutoModelForCausalLM
# model = AutoModelForCausalLM.from_pretrained("gpt2")
# total = sum(p.numel() for p in model.parameters())
# print(f"GPT-2 small has {total:,} parameters")
