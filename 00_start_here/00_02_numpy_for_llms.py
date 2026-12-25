# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 2: NumPy for LLMs: vectors, matrices and softmax
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 2 in the sidebar)
# Run locally: python 00_start_here/00_02_numpy_for_llms.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

# 1. A vector: one token represented by 3 numbers
x = np.array([1.0, 2.0, 3.0])
print("vector x:", x, "shape:", x.shape)

# 2. A matrix of weights: turns 3 numbers into 4 numbers
W = np.array([[0.1, 0.0, 0.2, -0.1],
              [0.0, 0.3, 0.1,  0.2],
              [0.2, 0.1, 0.0,  0.1]])
h = x @ W                      # matrix multiplication (the core of every layer)
print("x @ W =", np.round(h, 2), "shape:", h.shape)

# 3. A batch: 2 tokens at once, shape (2, 3) @ (3, 4) -> (2, 4)
X = np.array([[1.0, 2.0, 3.0],
              [0.5, 0.5, 0.5]])
print("batch result shape:", (X @ W).shape)

# 4. Softmax: scores (logits) -> probabilities
def softmax(z):
    z = z - np.max(z)          # subtract the max for numerical safety
    e = np.exp(z)
    return e / e.sum()

logits = np.array([2.0, 1.0, 0.1])
probs = softmax(logits)
print("logits:", logits)
print("probabilities:", np.round(probs, 3), "sum =", round(probs.sum(), 3))

# 5. The safety trick matters: huge scores would overflow without it
print("softmax of [1000, 1001]:", np.round(softmax(np.array([1000.0, 1001.0])), 3))
