# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 46: Project 1: build a mini language model end to end
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 46 in the sidebar)
# Run locally: python 05_hands_on_projects/05_01_project_mini_language_model.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

# ---------- helper: a tiny word-level language model (same design as lesson "Train a tiny neural LM") ----------
def build_vocab(*texts):
    words = sorted(set(w for t in texts for w in t.split()))
    return words, {w: i for i, w in enumerate(words)}

def make_examples(text, stoi, block):
    ids = [stoi[w] for w in text.split()]
    X = np.array([ids[i:i + block] for i in range(len(ids) - block)])
    Y = np.array(ids[block:])
    return X, Y

def init_model(V, block, emb=16, hidden=64, seed=0):
    r = np.random.default_rng(seed)
    return {"C": r.normal(0, 0.3, (V, emb)),
            "W1": r.normal(0, 1 / np.sqrt(block * emb), (block * emb, hidden)), "b1": np.zeros(hidden),
            "W2": r.normal(0, 0.1, (hidden, V)), "b2": np.zeros(V)}

def add_lora(P, rank=2, alpha=4, seed=1):
    """LoRA adapters for W1 and W2: W_eff = W + (A @ B) * alpha / rank. B starts at zero."""
    r = np.random.default_rng(seed)
    for name in ["W1", "W2"]:
        n_in, n_out = P[name].shape
        P[name + "_A"] = r.normal(0, 1 / np.sqrt(n_in), (n_in, rank))
        P[name + "_B"] = np.zeros((rank, n_out))
    P["lora_scale"] = alpha / rank
    return P

def eff(P, name):
    if name + "_A" in P:
        return P[name] + P[name + "_A"] @ P[name + "_B"] * P["lora_scale"]
    return P[name]

def forward(P, X):
    B = len(X)
    e = P["C"][X].reshape(B, -1)
    h = np.tanh(e @ eff(P, "W1") + P["b1"])
    logits = h @ eff(P, "W2") + P["b2"]
    logits = logits - logits.max(1, keepdims=True)
    p = np.exp(logits); p /= p.sum(1, keepdims=True)
    return p, (X, e, h)

def loss_of(P, X, Y, mask=None):
    p, _ = forward(P, X)
    nll = -np.log(p[np.arange(len(Y)), Y] + 1e-12)
    if mask is None:
        return float(nll.mean())
    return float((nll * mask).sum() / mask.sum())

def train(P, X, Y, steps=600, lr=0.5, batch=64, trainable=("C", "W1", "b1", "W2", "b2"), mask=None, seed=0, log_every=0):
    r = np.random.default_rng(seed)
    w = np.ones(len(Y)) if mask is None else mask.astype(float)
    for step in range(steps + 1):
        ix = r.integers(0, len(X), batch)
        xb, yb, wb = X[ix], Y[ix], w[ix]
        p, (xb, e, h) = forward(P, xb)
        d = p.copy(); d[np.arange(batch), yb] -= 1
        d *= (wb / max(wb.sum(), 1))[:, None]          # masked positions get zero gradient
        g = {"W2": h.T @ d, "b2": d.sum(0)}
        dh = d @ eff(P, "W2").T * (1 - h ** 2)
        g["W1"] = e.T @ dh; g["b1"] = dh.sum(0)
        de = (dh @ eff(P, "W1").T).reshape(batch, X.shape[1], -1)
        g["C"] = np.zeros_like(P["C"]); np.add.at(g["C"], xb, de)
        for name in ["W1", "W2"]:                      # LoRA gradients via the chain rule
            if name + "_A" in P:
                s = P["lora_scale"]
                g[name + "_A"] = g[name] @ P[name + "_B"].T * s
                g[name + "_B"] = P[name + "_A"].T @ g[name] * s
        for k in trainable:
            P[k] -= lr * g[k]
        if log_every and step % log_every == 0:
            print(f"  step {step:4}: loss {loss_of(P, X, Y, mask):.3f}")
    return P

def generate(P, itos, stoi, prompt, block, n=8, stop=None, greedy=True, seed=0):
    r = np.random.default_rng(seed); ids = [stoi[w] for w in prompt.split()]
    for _ in range(n):
        p, _ = forward(P, np.array([ids[-block:]]))
        i = int(np.argmax(p[0])) if greedy else int(r.choice(len(itos), p=p[0]))
        ids.append(i)
        if stop and itos[i] == stop:
            break
    return " ".join(itos[i] for i in ids)

def count(P, keys):
    return sum(P[k].size for k in keys)
# ---------- end of helper ----------

import itertools
# 1. data: sentences built from simple patterns, so validation sentences are NEW
#    combinations of familiar words, which a model can genuinely generalise to
subjects = ["the model", "the tokenizer", "the optimizer", "the trainer", "the student"]
verbs = ["reads", "updates", "checks", "stores", "counts"]
objects = ["the tokens", "the weights", "the loss", "the vectors", "the text"]
sentences = [f"{s} {v} {o} ." for s, v, o in itertools.product(subjects, verbs, objects)]
rng = np.random.default_rng(0); rng.shuffle(sentences)
val_sents, train_sents = sentences[:15], sentences[15:]          # 15 held-out sentences
train_text = " ".join(train_sents * 2)
val_text = " ".join(val_sents)
print(f"{len(sentences)} sentences: {len(train_sents)} for training, {len(val_sents)} held out")

# 2. tokenizer
block = 3
itos, stoi = build_vocab(train_text, val_text)
Xtr, Ytr = make_examples(train_text, stoi, block)
Xva, Yva = make_examples(val_text, stoi, block)
print(f"vocab {len(itos)} words | train examples {len(Ytr)} | validation examples {len(Yva)}")

# 3-4. model + training with validation checks
P = init_model(len(itos), block, emb=16, hidden=96, seed=0)
print(f"before training: val perplexity {np.exp(loss_of(P, Xva, Yva)):.1f} (vocab size {len(itos)})")
best_val, best = 1e9, None
for chunk in range(6):
    P = train(P, Xtr, Ytr, steps=100, lr=0.5, seed=chunk)
    tl, vl = loss_of(P, Xtr, Ytr), loss_of(P, Xva, Yva)
    flag = ""
    if vl < best_val:
        best_val, best, flag = vl, {k: v.copy() for k, v in P.items()}, "  <- best so far"
    print(f"after {100 * (chunk + 1):3} steps: train loss {tl:.3f} | val loss {vl:.3f} | val perplexity {np.exp(vl):6.1f}{flag}")
P = best                                            # keep the best checkpoint, as in lesson 22

# 5. inference with temperature and top-p
def sample(prompt, n=14, temperature=0.8, top_p=0.9, seed=1):
    r = np.random.default_rng(seed); ids = [stoi[w] for w in prompt.split()]
    for _ in range(n):
        p, _ = forward(P, np.array([ids[-block:]]))
        logits = np.log(p[0] + 1e-12) / temperature
        q = np.exp(logits - logits.max()); q /= q.sum()
        order = np.argsort(q)[::-1]; keep = order[:np.searchsorted(np.cumsum(q[order]), top_p) + 1]
        q2 = np.zeros_like(q); q2[keep] = q[keep]; q2 /= q2.sum()
        ids.append(int(r.choice(len(q2), p=q2)))
    return " ".join(itos[i] for i in ids)

print("\n" + sample("the model reads"))
print(sample("the student checks", temperature=0.5))

# 6. save and reload a checkpoint
np.savez("mini_lm.npz", **P)
loaded = dict(np.load("mini_lm.npz"))
print("\ncheckpoint reloads with identical predictions:",
      np.allclose(forward(P, Xva)[0], forward(loaded, Xva)[0]))
