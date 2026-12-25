# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 19: Train a bigram language model
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 19 in the sidebar)
# Run locally: python 02_llm_training/02_06_train_a_bigram_model.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

text = ("the cat sat on the mat. the dog sat on the log. "
        "the cat and the dog are friends. the sun is hot. ") * 4
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = np.array([stoi[c] for c in text])
xs, ys = data[:-1], data[1:]                       # (current, next) pairs
print(f"vocab {V}, training pairs {len(xs)}, starting loss should be about log(V) = {np.log(V):.2f}")

rng = np.random.default_rng(0)
W = rng.normal(0, 0.01, (V, V))                    # the whole model
lr, steps, batch = 2.0, 300, 256

for step in range(steps + 1):
    idx = rng.integers(0, len(xs), batch)
    x, y = xs[idx], ys[idx]
    logits = W[x]                                   # forward: look up rows
    logits = logits - logits.max(1, keepdims=True)
    probs = np.exp(logits); probs /= probs.sum(1, keepdims=True)
    loss = -np.mean(np.log(probs[np.arange(batch), y]))
    dlogits = probs.copy(); dlogits[np.arange(batch), y] -= 1; dlogits /= batch
    dW = np.zeros_like(W); np.add.at(dW, x, dlogits)   # backward
    W -= lr * dW                                        # update
    if step % 60 == 0:
        print(f"step {step:3}: loss {loss:.3f}")

def sample(start="t", n=60, seed=1):
    r = np.random.default_rng(seed); out = [stoi[start]]
    for _ in range(n):
        p = np.exp(W[out[-1]] - W[out[-1]].max()); p /= p.sum()
        out.append(int(r.choice(V, p=p)))
    return "".join(chars[i] for i in out)

print("\nsample:", sample())
print("after 't', most likely next:", repr(chars[int(np.argmax(W[stoi['t']]))]))
