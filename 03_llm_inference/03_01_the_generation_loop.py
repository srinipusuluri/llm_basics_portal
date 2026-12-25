# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 24: The generation loop
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 24 in the sidebar)
# Run locally: python 03_llm_inference/03_01_the_generation_loop.py   (needs only NumPy: pip install -r requirements.txt)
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

def generate(prompt, max_new_tokens=12, stop="."):
    words = prompt.split()
    for step in range(max_new_tokens):
        probs = softmax(next_logits(words))          # 1-2. logits -> probabilities
        token = vocab[int(np.argmax(probs))]         # 3. choose (greedy for now)
        words.append(token)                          # 4. append
        print(f"step {step + 1}: + {token!r:8} (p = {probs.max():.2f})")
        if token == stop:                            # stopping rule
            break
    return " ".join(words)

print("result:", generate("the dog is"))
print()
print("result:", generate("the cat", max_new_tokens=6))
