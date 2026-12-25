# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 1: How this classroom works
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 1 in the sidebar)
# Run locally: python 00_start_here/00_01_how_this_classroom_works.py   (needs only NumPy: pip install -r requirements.txt)
# Check that Python and NumPy are ready
import sys
import numpy as np

print("Python version:", sys.version.split()[0])
print("NumPy version:", np.__version__)

# The whole course in one line of thinking:
steps = ["text", "tokens", "vectors", "predict next token", "measure error", "update weights"]
print(" -> ".join(steps))

# A first taste: a model is just numbers. Here are 6 random "weights".
rng = np.random.default_rng(42)       # fixed seed, so everyone sees the same numbers
weights = rng.normal(0, 1, size=6)    # 6 numbers drawn from a bell curve
print("Our tiny model has", weights.size, "parameters:", np.round(weights, 2))
print("GPT-3 has about 175,000,000,000. Same idea, much bigger.")
print("(Your Python and NumPy versions may differ from the expected output.)")
