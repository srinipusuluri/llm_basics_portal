# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 25: Greedy decoding vs sampling
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 25 in the sidebar)
# Run locally: python 03_llm_inference/03_02_greedy_vs_sampling.py   (needs only NumPy: pip install -r requirements.txt)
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

def generate(prompt, greedy, seed=0, n=14):
    rng = np.random.default_rng(seed)
    words = prompt.split()
    for _ in range(n):
        p = softmax(next_logits(words))
        i = int(np.argmax(p)) if greedy else int(rng.choice(V, p=p))
        words.append(vocab[i])
    return " ".join(words)

print("greedy  :", generate("the", greedy=True))
for s in [1, 2, 3]:
    print(f"seed {s}  :", generate("the", greedy=False, seed=s))

p = softmax(next_logits(["the"]))
top = np.argsort(p)[::-1][:5]
print("\nafter 'the':", {vocab[i]: round(float(p[i]), 2) for i in top})
