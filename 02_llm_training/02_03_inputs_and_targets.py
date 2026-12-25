# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 16: Inputs and shifted targets
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 16 in the sidebar)
# Run locally: python 02_llm_training/02_03_inputs_and_targets.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

text = "hello world, hello llm"
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = np.array([stoi[c] for c in text])
print("token stream:", data)

block_size, batch_size = 8, 3
rng = np.random.default_rng(0)

def get_batch():
    starts = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[s:s + block_size] for s in starts])
    y = np.stack([data[s + 1:s + block_size + 1] for s in starts])   # shifted by one
    return x, y

x, y = get_batch()
print("x shape:", x.shape, " y shape:", y.shape)
decode = lambda ids: "".join(chars[i] for i in ids)
print("first window x:", repr(decode(x[0])))
print("first window y:", repr(decode(y[0])))

print("\nThe", block_size, "training examples hidden inside window 0:")
for t in range(block_size):
    context = decode(x[0, :t + 1])
    target = decode([y[0, t]])
    print(f"  {context!r:12} -> {target!r}")
