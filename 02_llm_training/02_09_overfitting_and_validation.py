# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 22: Validation, overfitting and checkpoints
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 22 in the sidebar)
# Run locally: python 02_llm_training/02_09_overfitting_and_validation.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

train_text = "the cat sat on the mat. the cat ate. the mat is red. " * 2
val_text   = "the dog sat on the rug. the dog ran. "
chars = sorted(set(train_text + val_text)); V = len(chars)
enc = lambda s: np.array([chars.index(c) for c in s])
tr, va = enc(train_text), enc(val_text)

rng = np.random.default_rng(0)
W = rng.normal(0, 0.01, (V, V))          # bigram model with lots of freedom

def loss_on(d, W):
    lg = W[d[:-1]]; lg = lg - lg.max(1, keepdims=True)
    p = np.exp(lg); p /= p.sum(1, keepdims=True)
    return -np.mean(np.log(p[np.arange(len(d) - 1), d[1:]] + 1e-12))

best_val, best_W, patience, bad = 1e9, None, 5, 0
for epoch in range(1, 201):
    x, y = tr[:-1], tr[1:]
    lg = W[x] - W[x].max(1, keepdims=True); p = np.exp(lg); p /= p.sum(1, keepdims=True)
    p[np.arange(len(y)), y] -= 1
    dW = np.zeros_like(W); np.add.at(dW, x, p / len(y))
    W -= 5.0 * dW
    if epoch % 10 == 0:
        tl, vl = loss_on(tr, W), loss_on(va, W)
        flag = ""
        if vl < best_val:
            best_val, best_W, bad, flag = vl, W.copy(), 0, "  <- new best, checkpoint saved"
        else:
            bad += 1
        print(f"epoch {epoch:3}: train {tl:.3f}  val {vl:.3f}{flag}")
        if bad >= patience:
            print(f"early stop: no improvement for {patience} checks")
            break
print(f"best validation loss kept: {best_val:.3f}")
