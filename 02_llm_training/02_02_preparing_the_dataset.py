# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 15: Preparing the dataset
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 15 in the sidebar)
# Run locally: python 02_llm_training/02_02_preparing_the_dataset.py   (needs only NumPy: pip install -r requirements.txt)
import re, hashlib, random

docs = [
    {"text": "Transformers use attention to mix information.", "source": "notes"},
    {"text": "Transformers use attention to mix information.", "source": "copy"},
    {"text": "!!!! $$$$ ####", "source": "spam"},
    {"text": "Contact me at student@example.com for the slides.", "source": "forum"},
    {"text": "Tokenizers turn text into integer IDs.", "source": "notes"},
    {"text": "hi", "source": "chat"},
    {"text": "Embeddings map tokens to vectors that carry meaning.", "source": "book"},
    {"text": "Cross-entropy measures next-token prediction error.", "source": "book"},
    {"text": "Fine-tuning adapts a base model to a task.", "source": "notes"},
]
print("start:", len(docs), "documents")

# 1. exact dedup by hash of normalised text
seen, out = set(), []
for d in docs:
    h = hashlib.md5(d["text"].strip().lower().encode()).hexdigest()
    if h not in seen:
        seen.add(h); out.append(d)
print("after dedup:", len(out))

# 2. quality: at least 4 words and mostly letters
def good(t):
    letters = sum(c.isalpha() for c in t) / max(1, len(t))
    return len(t.split()) >= 4 and letters > 0.6
out = [d for d in out if good(d["text"])]
print("after quality filter:", len(out))

# 3. privacy: mask email addresses
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
for d in out:
    d["text"] = EMAIL.sub("<EMAIL>", d["text"])
print("privacy example:", [d["text"] for d in out if "<EMAIL>" in d["text"]])

# 4. split with a fixed seed: 60% train, 20% validation, 20% test
random.seed(42); random.shuffle(out)
n = len(out); a, b = int(0.6 * n), int(0.8 * n)
train, val, test = out[:a], out[a:b], out[b:]
print(f"train={len(train)} val={len(val)} test={len(test)}")
assert not {d["text"] for d in train} & {d["text"] for d in test}, "leak!"
print("no overlap between train and test: OK")
