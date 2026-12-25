# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 7: Embeddings: tokens become vectors
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 7 in the sidebar)
# Run locally: python 01_llm_basics/01_04_embeddings_and_similarity.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

# A toy embedding table: dimensions = [royalty, male, female, fruit]
vocab = ["king", "queen", "man", "woman", "apple", "banana"]
E = np.array([
    [0.95, 0.90, 0.05, 0.00],   # king
    [0.95, 0.05, 0.90, 0.00],   # queen
    [0.05, 0.90, 0.05, 0.00],   # man
    [0.05, 0.05, 0.90, 0.00],   # woman
    [0.00, 0.00, 0.00, 0.95],   # apple
    [0.00, 0.00, 0.00, 0.90],   # banana
])
idx = {w: i for i, w in enumerate(vocab)}

def embed(word):
    return E[idx[word]]                     # an embedding lookup is just a row index

def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

print("embedding of 'queen':", embed("queen"))
for a, b in [("king", "queen"), ("man", "woman"), ("king", "apple"), ("apple", "banana")]:
    print(f"cos({a}, {b}) = {cosine(embed(a), embed(b)):.2f}")

# The famous analogy: king - man + woman ≈ queen
target = embed("king") - embed("man") + embed("woman")
scores = {w: cosine(target, embed(w)) for w in vocab if w not in ("king", "man", "woman")}
print("king - man + woman ->", max(scores, key=scores.get))

# In a real model, a batch of token IDs looks up many rows at once
token_ids = np.array([0, 2, 4])
print("lookup shape for 3 tokens:", E[token_ids].shape)


# ----------------------------------------------------------------------
# REAL-WORLD VERSION (run in Google Colab or with requirements-hf.txt installed)
# # Real-world version: sentence embeddings for semantic search
# pip install sentence-transformers
# from sentence_transformers import SentenceTransformer, util
# m = SentenceTransformer("all-MiniLM-L6-v2")
# v = m.encode(["I want a refund", "Please give my money back", "The weather is nice"])
# print(v.shape)
# print(util.cos_sim(v[0], v[1:]))
