# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 27: Top-k and top-p (nucleus) sampling
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 27 in the sidebar)
# Run locally: python 03_llm_inference/03_04_top_k_and_top_p.py   (needs only NumPy: pip install -r requirements.txt)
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

def top_k_filter(p, k):
    keep = np.argsort(p)[::-1][:k]
    out = np.zeros_like(p); out[keep] = p[keep]
    return out / out.sum()

def top_p_filter(p, top_p):
    order = np.argsort(p)[::-1]
    cumulative = np.cumsum(p[order])
    cutoff = int(np.searchsorted(cumulative, top_p)) + 1     # smallest set reaching top_p
    keep = order[:cutoff]
    out = np.zeros_like(p); out[keep] = p[keep]
    return out / out.sum()

def show(p, label):
    nz = [(vocab[i], round(float(p[i]), 2)) for i in np.argsort(p)[::-1] if p[i] > 0]
    print(f"{label:16} {len(nz):2} tokens: {nz[:6]}{' ...' if len(nz) > 6 else ''}")

p_unsure = softmax(next_logits(["the"]))       # many plausible next words
p_sure   = softmax(next_logits(["sat"]))       # almost certainly "on"

for name, p in [("after 'the'", p_unsure), ("after 'sat'", p_sure)]:
    print(f"--- {name} ---")
    show(top_k_filter(p, 3), "top-k (k=3)")
    for tp in [0.5, 0.9]:
        show(top_p_filter(p, tp), f"top-p (p={tp})")

rng = np.random.default_rng(0); words = ["the"]
for _ in range(12):
    p = top_p_filter(softmax(next_logits(words) / 0.8), 0.9)
    words.append(vocab[int(rng.choice(V, p=p))])
print("\nT=0.8, top-p=0.9 sample:", " ".join(words))


# ----------------------------------------------------------------------
# REAL-WORLD VERSION (run in Google Colab or with requirements-hf.txt installed)
# # Real-world version: the same controls in Hugging Face generate()
# pip install "transformers<5" torch
# from transformers import AutoTokenizer, AutoModelForCausalLM
# tok = AutoTokenizer.from_pretrained("distilgpt2")
# model = AutoModelForCausalLM.from_pretrained("distilgpt2")
# inputs = tok("The future of AI is", return_tensors="pt")
# out = model.generate(**inputs, max_new_tokens=30, do_sample=True,
#                      temperature=0.7, top_k=50, top_p=0.9, pad_token_id=tok.eos_token_id)
# print(tok.decode(out[0], skip_special_tokens=True))
