# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 37: Supervised fine-tuning with loss masking
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 37 in the sidebar)
# Run locally: python 04_llm_fine_tuning/04_04_sft_with_loss_masking.py   (needs only NumPy: pip install -r requirements.txt)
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

pairs = [("what is a token", "a piece of text"),
         ("what is an embedding", "a vector for a token"),
         ("what is the loss", "how wrong the model is"),
         ("what does attention do", "it mixes token information")]
block = 4
seqs = [f"<user> {q} <bot> {a} <end>" for q, a in pairs]
itos, stoi = build_vocab(*seqs, "<pad>")

X, Y, M = [], [], []
for s in seqs * 10:
    toks = ["<pad>"] * block + s.split()
    bot = toks.index("<bot>")
    for i in range(len(toks) - block):
        X.append([stoi[w] for w in toks[i:i + block]])
        Y.append(stoi[toks[i + block]])
        M.append(1 if i + block > bot else 0)        # 1 only for tokens after <bot>
X, Y, M = np.array(X), np.array(Y), np.array(M)
print(f"{len(Y)} positions, {M.sum()} of them are answer tokens that count in the loss")

toks = ["<pad>"] * block + seqs[0].split()
print("\ntoken    -> mask")
for i in range(len(toks) - block):
    print(f"  {toks[i + block]:10} {M[i]}")

mask_prompt = True
P = init_model(len(itos), block, seed=0)
P = train(P, X, Y, steps=800, lr=0.5, mask=M if mask_prompt else None, log_every=400)
print(f"loss on answer tokens only: {loss_of(P, X, Y, M):.3f}")

print()
for q, _ in pairs:
    out = generate(P, itos, stoi, "<pad> " * block + f"<user> {q} <bot>", block, n=8, stop="<end>")
    print(out.replace("<pad> ", ""))


# ----------------------------------------------------------------------
# REAL-WORLD VERSION (run in Google Colab or with requirements-hf.txt installed)
# # Real-world version: the -100 label convention used by Hugging Face trainers
# pip install torch
# import torch, torch.nn.functional as F
# logits = torch.randn(1, 6, 50)                 # (batch, positions, vocab)
# labels = torch.tensor([[-100, -100, -100, 7, 12, 3]])   # prompt positions are ignored
# loss = F.cross_entropy(logits.view(-1, 50), labels.view(-1), ignore_index=-100)
# print(loss)
