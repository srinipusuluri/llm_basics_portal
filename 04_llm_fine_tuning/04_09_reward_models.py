# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 42: Preference data and reward models
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 42 in the sidebar)
# Run locally: python 04_llm_fine_tuning/04_09_reward_models.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

features = ["correct", "polite", "concise", "uses_jargon"]
# Each response is described by 4 features (1 = yes, 0 = no)
pairs = [  # (chosen, rejected)
    ([1, 1, 1, 0], [1, 0, 1, 0]),   # polite beats rude
    ([1, 1, 1, 0], [0, 1, 1, 0]),   # correct beats wrong
    ([1, 1, 1, 0], [1, 1, 0, 1]),   # concise and plain beats long and jargon-heavy
    ([1, 0, 1, 0], [0, 1, 1, 0]),   # correct but blunt beats polite but wrong
    ([1, 1, 0, 0], [1, 1, 0, 1]),   # plain words beat jargon
    ([1, 1, 1, 1], [0, 1, 1, 0]),
]
C = np.array([p[0] for p in pairs], float)
R = np.array([p[1] for p in pairs], float)

w = np.zeros(len(features))                       # the reward model: r(x) = w · x
sigmoid = lambda z: 1 / (1 + np.exp(-z))
for step in range(501):
    margin = C @ w - R @ w                        # r_chosen - r_rejected
    loss = -np.mean(np.log(sigmoid(margin)))      # Bradley-Terry loss
    grad = -((1 - sigmoid(margin))[:, None] * (C - R)).mean(0)
    w -= 0.5 * grad
    if step % 100 == 0:
        print(f"step {step}: loss {loss:.3f}  accuracy {np.mean(margin > 0):.2f}")

print("\nlearned reward weights:")
for f, v in zip(features, w):
    print(f"  {f:12} {v:+.2f}")

candidates = {"correct, polite, short": [1, 1, 1, 0], "correct, rude, short": [1, 0, 1, 0],
              "wrong but friendly": [0, 1, 1, 0], "correct, jargon, long": [1, 1, 0, 1]}
print("\nranking new answers by reward:")
for name, x in sorted(candidates.items(), key=lambda kv: -np.dot(w, kv[1])):
    print(f"  {np.dot(w, x):+.2f}  {name}")
