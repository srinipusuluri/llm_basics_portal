# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 47: Project 2: fine-tune a tutor bot with LoRA
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 47 in the sidebar)
# Run locally: python 05_hands_on_projects/05_02_project_tutor_bot_with_lora.py   (needs only NumPy: pip install -r requirements.txt)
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

notes = """the model reads tokens . the tokenizer turns text into tokens . each token becomes a vector .
attention lets each token look at earlier tokens . the transformer stacks many blocks .
training lowers the loss . the loss measures how wrong the next token guess is .
the optimizer updates the weights . fine tuning adapts the model to a task .
lora trains small matrices and keeps the base model frozen .
inference generates one token at a time . sampling picks the next token at random .
temperature changes how random the choice is . the cache stores keys and values .
""" * 3

block = 4
train_pairs = [("what is a token", "a small piece of text"),
               ("what does attention do", "it lets tokens look at earlier tokens"),
               ("what does training do", "it lowers the loss"),
               ("what does lora train", "small matrices with a frozen base")]
paraphrases = [("what is a token exactly", "a small piece of text"),
               ("what does the attention do", "it lets tokens look at earlier tokens")]

template = lambda q, a="": f"<user> {q} <bot> {a}".strip()
all_text = [notes] + [template(q, a) + " <end>" for q, a in train_pairs + paraphrases]
itos, stoi = build_vocab(*all_text, "<pad>")
V = len(itos)

# Stage 1: pretrain on notes
Xn, Yn = make_examples(notes, stoi, block)
base = train(init_model(V, block, emb=16, hidden=96, seed=0), Xn, Yn, steps=800, lr=0.5)
print(f"stage 1 pretraining done: notes loss {loss_of(base, Xn, Yn):.3f}")

# Stage 2: SFT data with loss masking
X, Y, M = [], [], []
for q, a in train_pairs * 10:
    toks = ["<pad>"] * block + (template(q, a) + " <end>").split()
    bot = toks.index("<bot>")
    for i in range(len(toks) - block):
        X.append([stoi[w] for w in toks[i:i + block]]); Y.append(stoi[toks[i + block]])
        M.append(int(i + block > bot))
X, Y, M = np.array(X), np.array(Y), np.array(M)

def answer(P, q):
    out = generate(P, itos, stoi, "<pad> " * block + template(q), block, n=10, stop="<end>")
    return out.split("<bot>")[-1].replace("<end>", "").strip()

def score(P, pairs):
    return sum(answer(P, q) == a for q, a in pairs) / len(pairs)

print(f"before fine-tuning: seen {score(base, train_pairs):.2f} | paraphrased {score(base, paraphrases):.2f}")
print("  base model answer:", repr(answer(base, "what is a token")))

# Stage 3: LoRA fine-tuning (base frozen) + evaluation
bot = add_lora({k: v.copy() for k, v in base.items()}, rank=8, alpha=16)
keys = ["W1_A", "W1_B", "W2_A", "W2_B"]
bot = train(bot, X, Y, steps=800, lr=0.2, mask=M, trainable=keys)
print(f"after LoRA SFT   : seen {score(bot, train_pairs):.2f} | paraphrased {score(bot, paraphrases):.2f}")
print(f"trainable LoRA parameters: {count(bot, keys)} of {count(base, ['C', 'W1', 'b1', 'W2', 'b2'])}")
print()
for q, _ in train_pairs + paraphrases:
    print(f"Q: {q:30} A: {answer(bot, q)}")
