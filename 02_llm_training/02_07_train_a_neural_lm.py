# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 20: Train a tiny neural language model
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 20 in the sidebar)
# Run locally: python 02_llm_training/02_07_train_a_neural_lm.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

text = ("the cat sat on the mat. the dog sat on the log. "
        "the cat and the dog are friends. the sun is hot. ") * 4
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = np.array([stoi[c] for c in text])

block, emb, hidden = 3, 10, 64
X = np.stack([data[i:i + block] for i in range(len(data) - block)])   # (N, 3)
Y = data[block:]                                                       # (N,)

rng = np.random.default_rng(0)
C  = rng.normal(0, 0.3, (V, emb))
W1 = rng.normal(0, 1 / np.sqrt(block * emb), (block * emb, hidden)); b1 = np.zeros(hidden)
W2 = rng.normal(0, 0.1, (hidden, V)); b2 = np.zeros(V)
params = [C, W1, b1, W2, b2]
print("parameters:", sum(p.size for p in params))

lr, batch = 0.5, 128
for step in range(1501):
    ix = rng.integers(0, len(X), batch)
    xb, yb = X[ix], Y[ix]
    # forward
    e = C[xb].reshape(batch, -1)                  # (B, 30) concatenated embeddings
    h = np.tanh(e @ W1 + b1)                      # (B, 64)
    logits = h @ W2 + b2                          # (B, V)
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits); p /= p.sum(1, keepdims=True)
    loss = -np.mean(np.log(p[np.arange(batch), yb]))
    # backward (chain rule, layer by layer)
    dlog = p; dlog[np.arange(batch), yb] -= 1; dlog /= batch
    dW2 = h.T @ dlog; db2 = dlog.sum(0)
    dh = dlog @ W2.T * (1 - h ** 2)               # derivative of tanh
    dW1 = e.T @ dh; db1 = dh.sum(0)
    de = (dh @ W1.T).reshape(batch, block, emb)
    dC = np.zeros_like(C); np.add.at(dC, xb, de)
    for prm, g in zip(params, [dC, dW1, db1, dW2, db2]):
        prm -= lr * g
    if step % 300 == 0:
        print(f"step {step:4}: loss {loss:.3f}")

def generate(prompt="the ", n=80, seed=0):
    r = np.random.default_rng(seed); ids = [stoi[c] for c in prompt]
    for _ in range(n):
        ctx = ([stoi[" "]] * block + ids)[-block:]          # pad with spaces if the prompt is short
        h = np.tanh(C[ctx].reshape(-1) @ W1 + b1)
        lg = h @ W2 + b2; pr = np.exp(lg - lg.max()); pr /= pr.sum()
        ids.append(int(r.choice(V, p=pr)))
    return "".join(chars[i] for i in ids)

print("\nsample:", generate())


# ----------------------------------------------------------------------
# REAL-WORLD VERSION (run in Google Colab or with requirements-hf.txt installed)
# # Real-world version: the same training step in PyTorch, with autograd
# pip install torch
# import torch, torch.nn as nn, torch.nn.functional as F
# V, block, emb, hidden = 30, 3, 10, 64
# model = nn.Sequential(nn.Embedding(V, emb), nn.Flatten(), nn.Linear(block * emb, hidden),
#                       nn.Tanh(), nn.Linear(hidden, V))
# opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
# x = torch.randint(0, V, (128, block)); y = torch.randint(0, V, (128,))
# loss = F.cross_entropy(model(x), y)
# loss.backward()        # backprop is automatic
# opt.step(); opt.zero_grad()
# print(loss.item())
