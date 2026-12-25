# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 9: Self-attention from scratch
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 9 in the sidebar)
# Run locally: python 01_llm_basics/01_06_self_attention.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np
np.set_printoptions(precision=2, suppress=True)

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

tokens = ["the", "animal", "was", "tired", "it"]
rng = np.random.default_rng(1)
d_model, d_k = 8, 4
X = rng.normal(0, 1, size=(len(tokens), d_model))      # token vectors (5, 8)
X[4] = X[1] + rng.normal(0, 0.1, size=d_model)          # pretend training made 'it' similar to 'animal'

# Learned projection matrices (random here; trained in a real model).
# We share Wq and Wk so similar tokens give matching queries and keys.
Wq = rng.normal(0, 0.5, size=(d_model, d_k))
Wk = Wq.copy()
Wv = rng.normal(0, 0.5, size=(d_model, d_k))
Q, K, V = X @ Wq, X @ Wk, X @ Wv                        # each (5, 4)

scores = Q @ K.T / np.sqrt(d_k)                         # (5, 5): every token vs every token
weights = softmax(scores, axis=-1)                      # each row adds up to 1
out = weights @ V                                       # (5, 4): blended values

print("attention weights (row = query token, column = key token):")
print("        " + "  ".join(f"{t[:5]:>5}" for t in tokens))
for t, row in zip(tokens, weights):
    print(f"{t:>7} " + "  ".join(f"{w:5.2f}" for w in row))
print("\nrow sums:", weights.sum(axis=1))
print("output shape:", out.shape)
print("'it' pays most attention to:", tokens[int(np.argmax(weights[-1]))])
