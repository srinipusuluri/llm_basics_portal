# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 6: Build a BPE tokenizer from scratch
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 6 in the sidebar)
# Run locally: python 01_llm_basics/01_03_build_a_bpe_tokenizer.py   (needs only NumPy: pip install -r requirements.txt)
from collections import Counter

corpus = "low lower lowest new newer newest wide wider widest " * 3
# Each word becomes a tuple of characters, with an end-of-word marker
words = Counter(tuple(w) + ("</w>",) for w in corpus.split())

def pair_counts(words):
    pairs = Counter()
    for word, freq in words.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += freq
    return pairs

def merge(words, pair):
    new = Counter()
    for word, freq in words.items():
        out, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
                out.append(word[i] + word[i + 1]); i += 2   # join the pair
            else:
                out.append(word[i]); i += 1
        new[tuple(out)] += freq
    return new

num_merges = 10
merges = []
for step in range(num_merges):
    pairs = pair_counts(words)
    best = max(pairs, key=pairs.get)          # the most frequent pair
    words = merge(words, best)
    merges.append(best)
    print(f"merge {step + 1:2}: {best[0]!r} + {best[1]!r} -> {best[0] + best[1]!r}")

def tokenize(word):
    sym = list(word) + ["</w>"]
    for pair in merges:                        # replay merges in learned order
        i = 0
        while i < len(sym) - 1:
            if (sym[i], sym[i + 1]) == pair:
                sym[i:i + 2] = [sym[i] + sym[i + 1]]
            else:
                i += 1
    return sym

for w in ["lowest", "newer", "slowest"]:
    print(f"{w:8} -> {tokenize(w)}")
