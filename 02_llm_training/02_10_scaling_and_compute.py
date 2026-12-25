# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 23: Scaling laws, compute and GPUs
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 23 in the sidebar)
# Run locally: python 02_llm_training/02_10_scaling_and_compute.py   (needs only NumPy: pip install -r requirements.txt)
# Back-of-the-envelope training planner
gpu_flops = 312e12        # peak bfloat16 FLOP/s of one A100-class GPU
mfu = 0.4                 # model FLOPs utilisation: fraction of peak you actually get
n_gpus = 1024

def plan(n_params, tokens_per_param=20):
    D = n_params * tokens_per_param          # Chinchilla-style token count
    C = 6 * n_params * D                     # total training FLOPs
    seconds = C / (gpu_flops * mfu * n_gpus)
    return D, C, seconds / 86400

print(f"{'model':>6} | {'tokens':>8} | {'FLOPs':>9} | days on {n_gpus} GPUs | GPU-days")
for n in [125e6, 1e9, 7e9, 70e9]:
    D, C, days = plan(n)
    print(f"{n / 1e9:5.2f}B | {D / 1e9:7.0f}B | {C:9.2e} | {days:18.3f} | {days * n_gpus:8.1f}")

# Memory needed to train a 7B model with Adam in mixed precision
N = 7e9
mem = {"weights (bf16)": 2 * N, "gradients (bf16)": 2 * N,
       "Adam moments (fp32)": 8 * N, "master weights (fp32)": 4 * N}
print("\nTraining memory for a 7B model (before activations):")
for k, v in mem.items():
    print(f"  {k:22} {v / 1e9:6.0f} GB")
print(f"  {'total':22} {sum(mem.values()) / 1e9:6.0f} GB  -> must be sharded across several 80 GB GPUs")
