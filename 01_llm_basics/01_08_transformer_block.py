# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 11: The Transformer block
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 11 in the sidebar)
# Run locally: python 01_llm_basics/01_08_transformer_block.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

rng = np.random.default_rng(0)
vocab_size, d, T, n_layers = 20, 16, 6, 4

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True); e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

def layer_norm(x, eps=1e-5):
    mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps)

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

def make_block():
    s = 0.1
    return {"Wq": rng.normal(0, s, (d, d)), "Wk": rng.normal(0, s, (d, d)),
            "Wv": rng.normal(0, s, (d, d)), "Wo": rng.normal(0, s, (d, d)),
            "W1": rng.normal(0, s, (d, 4 * d)), "W2": rng.normal(0, s, (4 * d, d))}

def block(x, p):
    mask = np.triu(np.full((T, T), -np.inf), k=1)
    h = layer_norm(x)                                       # 1. normalise
    q, k, v = h @ p["Wq"], h @ p["Wk"], h @ p["Wv"]
    att = softmax(q @ k.T / np.sqrt(d) + mask) @ v          # 2. masked attention
    x = x + att @ p["Wo"]                                   # 3. residual
    h = layer_norm(x)
    x = x + gelu(h @ p["W1"]) @ p["W2"]                     # 4-5. MLP + residual
    return x

E = rng.normal(0, 0.5, (vocab_size, d))                     # embedding table
token_ids = np.array([3, 7, 1, 9, 4, 2])
x = E[token_ids]                                            # (T, d)
blocks = [make_block() for _ in range(n_layers)]
for i, p in enumerate(blocks):
    x = block(x, p)
    print(f"after block {i + 1}: shape {x.shape}")

logits = layer_norm(x) @ E.T                                # weight tying: reuse E
probs = softmax(logits[-1])                                 # next-token distribution
print("logits shape:", logits.shape)
print("top-3 next token ids:", np.argsort(probs)[::-1][:3], "probs:", np.round(np.sort(probs)[::-1][:3], 3))


# ----------------------------------------------------------------------
# REAL-WORLD VERSION (run in Google Colab or with requirements-hf.txt installed)
# # Real-world version: look inside GPT-2's architecture
# pip install "transformers<5" torch
# from transformers import AutoModelForCausalLM
# model = AutoModelForCausalLM.from_pretrained("gpt2")
# print(model.config.n_layer, "layers,", model.config.n_head, "heads, width", model.config.n_embd)
# print(model.transformer.h[0])   # one Transformer block
