# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 45: Merging and deploying adapters
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 45 in the sidebar)
# Run locally: python 04_llm_fine_tuning/04_12_merge_and_deploy_adapters.py   (needs only NumPy: pip install -r requirements.txt)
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

general = ("the cat sat on the mat . the dog ran in the park . the sun is hot today . "
           "the bird sang in the tree . the cat chased the dog . the dog chased the ball . "
           "the rain fell on the park . the child read a book . the book is on the mat . ") * 3
domain = ("the model reads the tokens . the model predicts the next token . "
          "the tokens become vectors . the vectors pass through attention . "
          "the model learns from the loss . the loss falls during training . ") * 3

block = 3
itos, stoi = build_vocab(general, domain)
Xg, Yg = make_examples(general, stoi, block)
Xd, Yd = make_examples(domain, stoi, block)
base = train(init_model(len(itos), block, seed=0), Xg, Yg, steps=800, lr=0.5)
lora_keys = ["W1_A", "W1_B", "W2_A", "W2_B"]

def make_adapter(X, Y, seed):
    P = add_lora({k: v.copy() for k, v in base.items()}, rank=4, alpha=8, seed=seed)
    P = train(P, X, Y, steps=600, lr=0.2, trainable=lora_keys, seed=seed)
    return {k: P[k] for k in lora_keys + ["lora_scale"]}

adapters = {"course_notes": make_adapter(Xd, Yd, 1), "stories": make_adapter(Xg, Yg, 2)}

def with_adapter(name):
    P = {k: v for k, v in base.items()}
    P.update(adapters[name])
    return P

# 1) merge one adapter into plain weights
P = with_adapter("course_notes")
merged = {k: base[k].copy() for k in ["C", "b1", "b2"]}
merged["W1"] = eff(P, "W1"); merged["W2"] = eff(P, "W2")
test = Xd[:20]
same = np.allclose(forward(P, test)[0], forward(merged, test)[0])
print("merged model gives the same outputs as base + adapter:", same)

# 2) serve two tasks from one base by swapping adapters
for name in adapters:
    print(f"adapter {name!r:15} ->", generate(with_adapter(name), itos, stoi, "the model reads" if name == "course_notes" else "the cat sat", block, n=5))

base_size = count(base, ["C", "W1", "b1", "W2", "b2"])
ad_size = sum(adapters["course_notes"][k].size for k in lora_keys)
print(f"\nbase parameters {base_size}, each adapter {ad_size} ({100 * ad_size / base_size:.1f}%)")


# ----------------------------------------------------------------------
# REAL-WORLD VERSION (run in Google Colab or with requirements-hf.txt installed)
# # Real-world version: merge a trained PEFT adapter into the base model
# pip install "transformers<5" peft torch
# from transformers import AutoModelForCausalLM
# from peft import LoraConfig, get_peft_model
# model = get_peft_model(AutoModelForCausalLM.from_pretrained("gpt2"),
#                        LoraConfig(r=8, lora_alpha=16, target_modules=["c_attn"], task_type="CAUSAL_LM"))
# # ... train here ...
# model.save_pretrained("my-adapter")          # a small adapter file
# merged = model.merge_and_unload()            # plain model, no adapter overhead
# merged.save_pretrained("my-merged-model")
