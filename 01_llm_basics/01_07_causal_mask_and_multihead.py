# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 10: Causal mask and multi-head attention
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 10 in the sidebar)
# Run locally: python 01_llm_basics/01_07_causal_mask_and_multihead.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np
np.set_printoptions(precision=2, suppress=True)

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

T, d_model, n_heads = 5, 8, 2
d_head = d_model // n_heads
rng = np.random.default_rng(0)
X = rng.normal(0, 1, size=(T, d_model))

# The causal mask: -inf above the diagonal
mask = np.triu(np.full((T, T), -np.inf), k=1)
print("causal mask:\n", mask)

def attention_head(X, Wq, Wk, Wv):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    scores = Q @ K.T / np.sqrt(Q.shape[-1])
    scores = scores + mask                     # block the future
    w = softmax(scores)
    return w @ V, w

heads, all_w = [], []
for h in range(n_heads):
    Wq, Wk, Wv = (rng.normal(0, 0.5, size=(d_model, d_head)) for _ in range(3))
    out, w = attention_head(X, Wq, Wk, Wv)
    heads.append(out); all_w.append(w)

print("\nhead 0 weights (lower-triangular):\n", all_w[0])
concat = np.concatenate(heads, axis=-1)         # (T, d_model)
Wo = rng.normal(0, 0.5, size=(d_model, d_model))
mha_out = concat @ Wo                           # final mixing matrix
print("\nmulti-head output shape:", mha_out.shape)
print("token 0 can only see itself:", all_w[0][0])
