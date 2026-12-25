# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 29: Beam search
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 29 in the sidebar)
# Run locally: python 03_llm_inference/03_06_beam_search.py   (needs only NumPy: pip install -r requirements.txt)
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

def logprobs(words):
    return np.log(softmax(next_logits(words)))

def beam_search(prompt, beam_width=3, steps=5):
    beams = [(prompt.split(), 0.0)]                      # (words, total log-prob)
    for _ in range(steps):
        candidates = []
        for words, score in beams:
            lp = logprobs(words)
            for i in np.argsort(-lp, kind="stable")[:beam_width]:  # best extensions (ties keep vocab order, like argmax)
                candidates.append((words + [vocab[i]], score + lp[i]))
        beams = sorted(candidates, key=lambda c: c[1], reverse=True)[:beam_width]
    return beams

for B in [1, 3]:
    print(f"beam width {B}:")
    for words, score in beam_search("the dog", beam_width=B):
        print(f"   {score:7.3f}  {' '.join(words)}")
