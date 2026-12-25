# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 14: The training lifecycle
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 14 in the sidebar)
# Run locally: python 02_llm_training/02_01_training_lifecycle.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

# Stage 1-3: data -> clean -> tokenize
raw = ["The cat sat.", "the cat sat.", "  ", "The dog ran.", "A bird flew!"]
clean = list(dict.fromkeys(t.strip().lower() for t in raw if t.strip()))   # dedupe + drop empty
print("cleaned data:", clean)
text = " ".join(clean)
vocab = sorted(set(text))
ids = np.array([vocab.index(c) for c in text])
print(f"{len(ids)} tokens, vocabulary of {len(vocab)} characters")

# Stage 4-8: a stand-in model with ONE parameter per vocab entry (a unigram model)
# It learns how often each character appears, by gradient descent on cross-entropy.
logits = np.zeros(len(vocab))
lr = 0.5
for step in range(201):
    probs = np.exp(logits - logits.max()); probs /= probs.sum()       # forward
    loss = -np.mean(np.log(probs[ids]))                               # cross-entropy
    grad = probs - np.bincount(ids, minlength=len(vocab)) / len(ids)  # backward (exact gradient)
    logits -= lr * grad                                               # optimizer step
    if step % 50 == 0:
        print(f"step {step:3}: loss {loss:.4f}")

best = np.argsort(probs)[::-1][:3]
print("most likely characters:", [repr(vocab[i]) for i in best])
