# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 30: KV cache: why generation can be fast
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 30 in the sidebar)
# Run locally: python 03_llm_inference/03_07_kv_cache.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np
rng = np.random.default_rng(0)
d = 16
Wq, Wk, Wv = (rng.normal(0, 0.3, (d, d)) for _ in range(3))

def softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()

prompt = rng.normal(0, 1, (4, d))           # 4 prompt token vectors
steps = 6
new_tokens = rng.normal(0, 1, (steps, d))   # stand-in for the vectors of generated tokens

# Without a cache: recompute K and V for the whole sequence every step
seq, outs_nocache, work_nocache = prompt.copy(), [], 0
for t in range(steps):
    seq = np.vstack([seq, new_tokens[t]])
    K, V = seq @ Wk, seq @ Wv              # recomputed for ALL tokens
    work_nocache += len(seq)
    q = seq[-1] @ Wq
    outs_nocache.append(softmax(q @ K.T / np.sqrt(d)) @ V)

# With a KV cache: compute K and V only for the new token
K_cache, V_cache = prompt @ Wk, prompt @ Wv  # prefill: process the prompt once
work_cache = len(prompt)
outs_cache = []
for t in range(steps):
    x = new_tokens[t]
    K_cache = np.vstack([K_cache, x @ Wk])   # append one row
    V_cache = np.vstack([V_cache, x @ Wv])
    work_cache += 1
    q = x @ Wq
    outs_cache.append(softmax(q @ K_cache.T / np.sqrt(d)) @ V_cache)

print("outputs identical:", np.allclose(outs_nocache, outs_cache))
print("token K/V projections without cache:", work_nocache)
print("token K/V projections with cache   :", work_cache)

# KV-cache memory for a 7B-class model (32 layers, 32 KV heads, head_dim 128, fp16)
per_token = 2 * 32 * 32 * 128 * 2           # K and V, bytes
for n in [1_000, 4_000, 32_000]:
    print(f"{n:6} tokens of context -> {per_token * n / 1e9:5.2f} GB of KV cache")
