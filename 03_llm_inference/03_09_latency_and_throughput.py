# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 32: Latency, throughput and batching
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 32 in the sidebar)
# Run locally: python 03_llm_inference/03_09_latency_and_throughput.py   (needs only NumPy: pip install -r requirements.txt)
params = 7e9
bytes_per_param = 2           # bfloat16
bandwidth = 2.0e12            # bytes/second of GPU memory bandwidth
gpu_flops = 300e12            # usable FLOP/s

model_bytes = params * bytes_per_param
print(f"model size: {model_bytes / 1e9:.0f} GB")

# Prefill: about 2 FLOPs per parameter per prompt token, done in parallel
prompt_tokens = 1000
ttft = 2 * params * prompt_tokens / gpu_flops
print(f"prefill of {prompt_tokens} tokens -> time to first token ~ {ttft * 1000:.0f} ms")

# Decode: each step reads all the weights once
step_time = model_bytes / bandwidth
print(f"decode step ~ {step_time * 1000:.1f} ms -> about {1 / step_time:.0f} tokens/s for one user")

print("\nbatch size | per-user tokens/s | total tokens/s")
for batch in [1, 4, 16, 64, 256, 1024]:
    # weights are read once per step for the whole batch; compute grows with batch size
    compute_time = 2 * params * batch / gpu_flops
    t = max(step_time, compute_time)
    print(f"{batch:10} | {1 / t:17.0f} | {batch / t:14.0f}")

answer_tokens = 300
print(f"\nA {answer_tokens}-token answer for one user takes about {ttft + answer_tokens * step_time:.1f} s")
