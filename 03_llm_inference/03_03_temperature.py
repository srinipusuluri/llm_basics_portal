# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 26: Temperature
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 26 in the sidebar)
# Run locally: python 03_llm_inference/03_03_temperature.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np
from collections import Counter, defaultdict

corpus = ("the cat sat on the mat . the cat ate the fish . the dog sat on the rug . "
          "the dog ate the bone . a cat is a pet . a dog is a pet . the sun is hot . "
          "the moon is bright . the cat likes the sun . the dog likes the moon . ").split()
vocab = sorted(set(corpus)); V = len(vocab); idx = {w: i for i, w in enumerate(vocab)}
counts = np.ones((V, V)) * 0.01                      # small smoothing for unseen pairs
for a, b in zip(corpus, corpus[1:]):
    counts[idx[a], idx[b]] += 1
LOGITS = np.log(counts / counts.sum(1, keepdims=True))   # "trained" next-word logits

def next_logits(context_words):
    return LOGITS[idx[context_words[-1]]].copy()     # a bigram model: looks at the last word

def softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()

logits = next_logits(["the"])

def entropy_bits(p):
    return float(-(p * np.log2(p + 1e-12)).sum())

print("Effect of temperature on the distribution after 'the':")
for T in [0.2, 0.7, 1.0, 1.5]:
    p = softmax(logits / T)
    top = np.argsort(p)[::-1][:3]
    shown = ", ".join(f"{vocab[i]}={p[i]:.2f}" for i in top)
    print(f"T={T:<4} entropy={entropy_bits(p):.2f} bits | {shown}")

def sample(T, seed, n=10):
    rng = np.random.default_rng(seed); words = ["the"]
    for _ in range(n):
        p = softmax(next_logits(words) / T)
        words.append(vocab[int(rng.choice(V, p=p))])
    return " ".join(words)

print()
for T in [0.2, 1.0, 1.5]:
    print(f"T={T}:", sample(T, seed=4))
