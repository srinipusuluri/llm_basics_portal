# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 31: Quantization: smaller and faster models
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 31 in the sidebar)
# Run locally: python 03_llm_inference/03_08_quantization.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np
rng = np.random.default_rng(0)
W = rng.normal(0, 0.02, (256, 256)).astype(np.float32)
W[3, 7] = 0.5                                        # one outlier weight, as real models have
x = rng.normal(0, 1, (8, 256)).astype(np.float32)
y_ref = x @ W.T

def quantize(W, bits, group_size):
    qmax = 2 ** (bits - 1) - 1                       # 127 for int8, 7 for int4
    Wg = W.reshape(W.shape[0], -1, group_size)       # split each row into groups
    scale = np.abs(Wg).max(-1, keepdims=True) / qmax
    q = np.clip(np.round(Wg / scale), -qmax, qmax).astype(np.int8)
    return q, scale

def dequantize(q, scale, shape):
    return (q * scale).reshape(shape).astype(np.float32)

def report(name, W_hat, bits, n_scales):
    err = np.abs(x @ W_hat.T - y_ref).mean() / np.abs(y_ref).mean()
    size = W.size * bits / 8 + n_scales * 2          # bytes (scales stored in fp16)
    print(f"{name:26} size {size / 1024:6.1f} KB   relative output error {err * 100:5.2f}%")

print(f"{'float32 original':26} size {W.nbytes / 1024:6.1f} KB")
for bits, group_size in [(8, 256), (4, 256), (4, 32)]:
    q, s = quantize(W, bits, group_size)
    report(f"int{bits}, group {group_size}", dequantize(q, s, W.shape), bits, s.size)

q, s = quantize(W, 8, 256)
print("\nfirst weights   :", np.round(W[0, :5], 4))
print("stored integers :", q.reshape(256, -1)[0, :5])
print("reconstructed   :", np.round(dequantize(q, s, W.shape)[0, :5], 4))


# ----------------------------------------------------------------------
# REAL-WORLD VERSION (run in Google Colab or with requirements-hf.txt installed)
# # Real-world version: load a model in 4-bit with bitsandbytes (needs a GPU runtime in Colab)
# pip install "transformers<5" accelerate bitsandbytes
# import torch
# from transformers import AutoModelForCausalLM, BitsAndBytesConfig
# bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
#                          bnb_4bit_compute_dtype=torch.bfloat16)
# model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", quantization_config=bnb, device_map="auto")
# print(f"memory footprint: {model.get_memory_footprint() / 1e6:.0f} MB")
