# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 48: Project 3: simulate an LLM inference server
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 48 in the sidebar)
# Run locally: python 05_hands_on_projects/05_03_project_inference_server.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

rng = np.random.default_rng(0)
requests = [{"id": i, "arrive": float(i * 0.05), "prompt": int(rng.integers(50, 400)),
             "out": int(rng.integers(20, 120))} for i in range(16)]

kv_bytes_per_token = 0.5e6          # about 0.5 MB per token for a 7B-class model
kv_budget = 6e9                     # GPU memory left for the KV cache
max_batch = 8
step_base, step_per_seq = 0.007, 0.0004    # seconds: read weights + small per-sequence cost
prefill_per_token = 0.00005

too_big = [r["id"] for r in requests if (r["prompt"] + r["out"]) * kv_bytes_per_token > kv_budget]
if too_big:
    raise ValueError(f"kv_budget is too small for requests {too_big}: raise it or shorten those requests")

t, waiting, running, done = 0.0, list(requests), [], []
used = 0.0
while waiting or running:
    # admit new requests if they have arrived, the batch has room, and the cache fits
    for r in list(waiting):
        need = (r["prompt"] + r["out"]) * kv_bytes_per_token
        if r["arrive"] <= t and len(running) < max_batch and used + need <= kv_budget:
            waiting.remove(r); used += need
            t += r["prompt"] * prefill_per_token          # prefill this prompt
            r.update(start=t, made=0, first=None); running.append(r)
    if not running:
        t = min(r["arrive"] for r in waiting); continue
    # one decode step for every running request
    t += step_base + step_per_seq * len(running)
    for r in list(running):
        r["made"] += 1
        if r["first"] is None:
            r["first"] = t
        if r["made"] == r["out"]:
            running.remove(r); used -= (r["prompt"] + r["out"]) * kv_bytes_per_token
            r["end"] = t; done.append(r)

ttft = [r["first"] - r["arrive"] for r in done]
total = [r["end"] - r["arrive"] for r in done]
tokens = sum(r["out"] for r in done)
print(f"served {len(done)} requests, {tokens} tokens in {t:.2f} s -> throughput {tokens / t:.0f} tokens/s")
print(f"time to first token: mean {np.mean(ttft) * 1000:.0f} ms, worst {np.max(ttft) * 1000:.0f} ms")
print(f"request latency    : mean {np.mean(total):.2f} s, worst {np.max(total):.2f} s")

# streaming: what one user sees, token by token
print("\nstreaming request 0:", end=" ")
for w in "The KV cache stores keys and values for every past token .".split():
    print(w, end=" ")
print()
