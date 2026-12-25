# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 17: Cross-entropy loss and perplexity
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 17 in the sidebar)
# Run locally: python 02_llm_training/02_04_cross_entropy_and_perplexity.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

V = 5                                  # vocabulary size
targets = np.array([2, 0, 4, 1])       # the correct next tokens for 4 positions

def cross_entropy(probs, targets):
    p_correct = probs[np.arange(len(targets)), targets]
    return float(-np.mean(np.log(p_correct)))

# A model that knows nothing: uniform over the vocabulary
uniform = np.full((4, V), 1 / V)
# A decent model: 0.7 on the right answer, the rest spread out
p_right = 0.7
good = np.full((4, V), (1 - p_right) / (V - 1))
good[np.arange(4), targets] = p_right
# A confidently wrong model
bad = np.full((4, V), 0.01)
bad[np.arange(4), (targets + 1) % V] = 0.96

for name, probs in [("uniform", uniform), ("good", good), ("confidently wrong", bad)]:
    loss = cross_entropy(probs, targets)
    print(f"{name:18} loss = {loss:.3f}   perplexity = {np.exp(loss):6.2f}")

print(f"\nlog(V) = {np.log(V):.3f}  <- every model starts here before training")
for p in [1.0, 0.9, 0.5, 0.1, 0.01]:
    print(f"P(correct) = {p:4}: loss contribution = {abs(np.log(p)):.2f}")
