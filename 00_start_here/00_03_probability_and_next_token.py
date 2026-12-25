# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 3: Probability and next-token prediction
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 3 in the sidebar)
# Run locally: python 00_start_here/00_03_probability_and_next_token.py   (needs only NumPy: pip install -r requirements.txt)
from collections import Counter, defaultdict
import math

corpus = """the cat sat on the mat . the dog sat on the rug .
the cat ate the fish . the dog ate the bone ."""
words = corpus.split()

# Count how often each word follows each other word (bigrams)
follow = defaultdict(Counter)
for a, b in zip(words, words[1:]):
    follow[a][b] += 1

def next_word_probs(word):
    counts = follow[word]
    total = sum(counts.values())
    return {w: c / total for w, c in counts.most_common()}

print("After 'the':", {w: round(p, 2) for w, p in next_word_probs("the").items()})
print("After 'sat':", next_word_probs("sat"))

# Probability of a sentence = product of next-word probabilities (chain rule)
def sentence_logprob(sentence):
    toks = sentence.split()
    logp = 0.0
    for a, b in zip(toks, toks[1:]):
        p = follow[a][b] / max(1, sum(follow[a].values()))
        if p == 0:
            return float("-inf")       # the model has never seen this pair
        logp += math.log(p)            # add logs instead of multiplying probabilities
    return logp

for s in ["the cat sat on the mat", "the dog ate the fish", "the mat ate the dog"]:
    lp = sentence_logprob(s)
    print(f"{s!r:28} log-prob = {lp:7.3f}   prob = {math.exp(lp):.4f}")
