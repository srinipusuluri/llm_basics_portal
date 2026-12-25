# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 28: Repetition penalty, stop sequences and limits
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 28 in the sidebar)
# Run locally: python 03_llm_inference/03_05_repetition_and_stopping.py   (needs only NumPy: pip install -r requirements.txt)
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

def generate(prompt, penalty=1.0, stop=None, max_new_tokens=14):
    words = prompt.split()
    for _ in range(max_new_tokens):
        logits = next_logits(words)
        for w in set(words):                                   # repetition penalty
            i = idx[w]
            logits[i] = logits[i] / penalty if logits[i] > 0 else logits[i] * penalty
        nxt = vocab[int(np.argmax(logits))]
        words.append(nxt)
        if stop and nxt == stop:
            break
    return " ".join(words)

print("no penalty      :", generate("the cat"))
print("penalty 1.5     :", generate("the cat", penalty=1.5))
print("stop at '.'     :", generate("the dog is", stop="."))
print("max 4 new tokens:", generate("the cat", max_new_tokens=4))
