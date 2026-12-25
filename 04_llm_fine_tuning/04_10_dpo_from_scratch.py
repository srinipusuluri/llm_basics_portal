# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 43: DPO: preference tuning without a reward model
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 43 in the sidebar)
# Run locally: python 04_llm_fine_tuning/04_10_dpo_from_scratch.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

answers = ["helpful and correct", "correct but rude", "confident but wrong", "refuses for no reason"]
n_prompts = 3
rng = np.random.default_rng(0)
ref_logits = rng.normal(0, 0.5, (n_prompts, 4))    # the frozen reference (SFT) model
logits = ref_logits.copy()                         # the policy we train starts as a copy

def logp(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))

# preference pairs: (prompt, chosen answer, rejected answer)
prefs = [(p, 0, c) for p in range(n_prompts) for c in (1, 2, 3)] + [(p, 1, 2) for p in range(n_prompts)]
beta, lr = 0.1, 1.0
sig = lambda z: 1 / (1 + np.exp(-z))

def dpo_loss(logits):
    lp, lref = logp(logits), logp(ref_logits)
    total = 0.0
    for p, c, r in prefs:
        z = beta * ((lp[p, c] - lref[p, c]) - (lp[p, r] - lref[p, r]))
        total += -np.log(sig(z))
    return total / len(prefs)

for step in range(201):
    lp, lref = logp(logits), logp(ref_logits)
    grad = np.zeros_like(logits)
    for p, c, r in prefs:
        z = beta * ((lp[p, c] - lref[p, c]) - (lp[p, r] - lref[p, r]))
        coef = -(1 - sig(z)) * beta / len(prefs)
        g = np.zeros(4); g[c] += 1; g[r] -= 1       # d(log p_c - log p_r)/d logits: the softmax terms cancel
        grad[p] += coef * g
    logits -= lr * grad
    if step % 50 == 0:
        print(f"step {step}: DPO loss {dpo_loss(logits):.4f}")

print("\nprompt 0: probability of each answer")
print(f"{'answer':24} {'reference':>9} {'after DPO':>9}")
for a, pr, pp in zip(answers, np.exp(logp(ref_logits))[0], np.exp(logp(logits))[0]):
    print(f"{a:24} {pr:9.2f} {pp:9.2f}")


# ----------------------------------------------------------------------
# REAL-WORLD VERSION (run in Google Colab or with requirements-hf.txt installed)
# # Real-world version: DPO with the TRL library (needs a GPU runtime for real models)
# pip install trl "transformers<5" datasets
# from datasets import Dataset
# from trl import DPOConfig, DPOTrainer
# from transformers import AutoModelForCausalLM, AutoTokenizer
# name = "Qwen/Qwen2.5-0.5B-Instruct"
# model = AutoModelForCausalLM.from_pretrained(name); tok = AutoTokenizer.from_pretrained(name)
# data = Dataset.from_list([{"prompt": "What is a token?",
#                            "chosen": "A token is a small piece of text the model reads.",
#                            "rejected": "Figure it out yourself."}] * 16)
# args = DPOConfig(output_dir="dpo-out", beta=0.1, per_device_train_batch_size=2, max_steps=10, report_to=[])
# DPOTrainer(model=model, args=args, train_dataset=data, processing_class=tok).train()
