# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 36: Instruction datasets and formatting
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 36 in the sidebar)
# Run locally: python 04_llm_fine_tuning/04_03_instruction_datasets.py   (needs only NumPy: pip install -r requirements.txt)
import json

raw = [
    {"instruction": "What is a token?", "output": "A token is a small piece of text, such as a word or part of a word."},
    {"instruction": "Define perplexity.", "output": "Perplexity is exp(loss); lower means the model is less surprised."},
    {"instruction": "What does LoRA train?", "output": "LoRA trains small low-rank matrices added to frozen weights."},
    {"instruction": "What is a token?", "output": "A token is a small piece of text, such as a word or part of a word."},
    {"instruction": "Explain RAG.", "output": ""},
]

def validate(records, max_chars=2000):
    seen, clean, problems = set(), [], []
    for i, r in enumerate(records):
        key = (r["instruction"].strip().lower(), r["output"].strip().lower())
        if not r["output"].strip():
            problems.append(f"record {i}: empty output"); continue
        if key in seen:
            problems.append(f"record {i}: duplicate"); continue
        if len(r["instruction"]) + len(r["output"]) > max_chars:
            problems.append(f"record {i}: too long"); continue
        seen.add(key); clean.append(r)
    return clean, problems

clean, problems = validate(raw)
print("problems found:", problems)
print("clean examples:", len(clean))

# Convert to chat-format JSONL, the common input format for fine-tuning tools
system = "You are a concise AI tutor."
lines = [json.dumps({"messages": [
    {"role": "system", "content": system},
    {"role": "user", "content": r["instruction"]},
    {"role": "assistant", "content": r["output"]}]}) for r in clean]
print("\nfirst JSONL line:\n" + lines[0])

# Render one example with a ChatML-style template, as the trainer will see it
m = json.loads(lines[0])["messages"]
rendered = "".join(f"<|im_start|>{x['role']}\n{x['content']}<|im_end|>\n" for x in m)
print("\nrendered for training:\n" + rendered)


# ----------------------------------------------------------------------
# REAL-WORLD VERSION (run in Google Colab or with requirements-hf.txt installed)
# # Real-world version: load and inspect an instruction dataset from the Hugging Face Hub
# pip install datasets
# from datasets import load_dataset
# ds = load_dataset("databricks/databricks-dolly-15k", split="train")
# print(ds)
# print(ds[0])
