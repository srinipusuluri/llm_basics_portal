# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 4: What is an LLM?
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 4 in the sidebar)
# Run locally: python 01_llm_basics/01_01_what_is_an_llm.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

# A fake "model": for each word, the probability of each next word.
model = {
    "the":    {"sun": 0.5, "moon": 0.3, "sky": 0.2},
    "a":      {"bright": 0.7, "dark": 0.3},
    "sun":    {"rises": 0.6, "shines": 0.4},
    "moon":   {"glows": 1.0},
    "sky":    {"is": 1.0},
    "is":     {"blue": 0.8, "dark": 0.2},
    "bright": {"sun": 1.0},
    "dark":   {"sky": 1.0},
    "rises": {"<end>": 1.0}, "shines": {"<end>": 1.0},
    "glows": {"<end>": 1.0}, "blue": {"<end>": 1.0},
}

def generate(start, greedy=True, seed=0, max_tokens=8):
    rng = np.random.default_rng(seed)
    text = [start]
    for _ in range(max_tokens):
        probs = model[text[-1]]                       # 1. the model predicts
        words, p = list(probs), np.array(list(probs.values()))
        if greedy:
            nxt = words[int(np.argmax(p))]            # 2a. pick the most likely
        else:
            nxt = rng.choice(words, p=p)              # 2b. or sample at random
        if nxt == "<end>":                            # 3. stop token
            break
        text.append(str(nxt))                         # 4. append and repeat
    return " ".join(text)

print("greedy :", generate("the"))
for s in range(3):
    print(f"sample {s}:", generate("the", greedy=False, seed=s))
print("start 'a':", generate("a"))


# ----------------------------------------------------------------------
# REAL-WORLD VERSION (run in Google Colab or with requirements-hf.txt installed)
# # Real-world version: the same loop with a real (small) LLM
# pip install "transformers<5" torch
# from transformers import pipeline
# gen = pipeline("text-generation", model="distilgpt2")
# print(gen("The sun", max_new_tokens=20, do_sample=False)[0]["generated_text"])
