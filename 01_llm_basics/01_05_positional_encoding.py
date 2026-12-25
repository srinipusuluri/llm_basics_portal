# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 8: Positional encoding: where is each token?
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 8 in the sidebar)
# Run locally: python 01_llm_basics/01_05_positional_encoding.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

def sinusoidal_pe(seq_len, d_model):
    pos = np.arange(seq_len)[:, None]                    # (seq_len, 1)
    i = np.arange(d_model // 2)[None, :]                 # (1, d_model/2)
    angle = pos / (10000 ** (2 * i / d_model))
    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angle)                          # even dimensions
    pe[:, 1::2] = np.cos(angle)                          # odd dimensions
    return pe

PE = sinusoidal_pe(seq_len=64, d_model=16)
print("PE shape:", PE.shape)
print("position 0, first 6 dims:", np.round(PE[0, :6], 3))
print("position 1, first 6 dims:", np.round(PE[1, :6], 3))

def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

print("\nsimilarity of position 10 to:")
for p in [10, 11, 12, 20, 50]:
    print(f"  position {p:2}: {cos(PE[10], PE[p]):.3f}")

# The model input = token embedding + position encoding
rng = np.random.default_rng(0)
tok_emb = rng.normal(0, 1, size=(5, 16))   # 5 tokens, 16 dims
x = tok_emb + PE[:5]
print("\ninput to the first layer:", x.shape)
