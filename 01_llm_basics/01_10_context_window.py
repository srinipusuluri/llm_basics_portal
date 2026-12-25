# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 13: Context window and token budget
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 13 in the sidebar)
# Run locally: python 01_llm_basics/01_10_context_window.py   (needs only NumPy: pip install -r requirements.txt)
def count_tokens(text):
    return max(1, round(len(text) / 4))          # rule of thumb: 4 characters per token

window = 400               # model's context window (tokens)
reserve_output = 100       # leave room for the answer

system = "You are a helpful tutor who explains LLMs simply. " * 2
retrieved = "Passage: Attention lets tokens look at each other. " * 4
history = [f"Turn {i}: the student asked a question about tokens and embeddings." for i in range(1, 21)]
user = "Can you explain the context window?"

def build_prompt(history):
    parts = [system, retrieved] + history + [user]
    return parts, sum(count_tokens(p) for p in parts)

parts, used = build_prompt(history)
print(f"before trimming: {used} tokens used, budget {window - reserve_output}")
while used > window - reserve_output and history:
    dropped = history.pop(0)                       # drop the oldest turn first
    parts, used = build_prompt(history)
    print(f"  dropped {dropped[:7]!r} -> now {used} tokens")
print(f"final: {used} tokens, {len(history)} history turns kept, {window - used} left for the answer")

# Attention cost grows with the square of the length
for n in [1_000, 2_000, 8_000, 32_000]:
    print(f"{n:6} tokens -> {n * n / 1e6:8.0f} million attention scores per head per layer")
