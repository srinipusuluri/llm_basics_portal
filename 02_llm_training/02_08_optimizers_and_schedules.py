# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 21: Optimizers and learning-rate schedules
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 21 in the sidebar)
# Run locally: python 02_llm_training/02_08_optimizers_and_schedules.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

# A stretched valley: steep in x, shallow in y. Minimum at (0, 0).
def loss(p):  return 10 * p[0] ** 2 + 0.1 * p[1] ** 2
def grad(p):  return np.array([20 * p[0], 0.2 * p[1]])

def run(opt, steps=100):
    p = np.array([1.0, 5.0]); m = np.zeros(2); v = np.zeros(2)
    for t in range(1, steps + 1):
        g = grad(p)
        if opt == "sgd":
            p -= 0.05 * g
        elif opt == "momentum":
            m = 0.9 * m + g; p -= 0.01 * m
        elif opt == "adam":
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g ** 2
            m_hat, v_hat = m / (1 - 0.9 ** t), v / (1 - 0.999 ** t)   # bias correction
            p -= 0.1 * m_hat / (np.sqrt(v_hat) + 1e-8)
    return loss(p)

for opt in ["sgd", "momentum", "adam"]:
    print(f"{opt:9} loss after 100 steps: {run(opt):.5f}")

# Warm-up + cosine learning-rate schedule
def lr_at(step, peak=3e-4, warmup=100, total=1000, floor=0.1):
    if step < warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * progress)))

print("\nstep -> learning rate")
for s in [0, 50, 100, 300, 550, 800, 1000]:
    bar = "#" * int(lr_at(s) / 3e-4 * 30)
    print(f"{s:5}  {lr_at(s):.2e}  {bar}")

# Gradient clipping
g = np.array([3.0, 4.0])              # norm 5
max_norm = 1.0
g_clipped = g * min(1.0, max_norm / np.linalg.norm(g))
print("\nclipped gradient:", g_clipped, "norm", np.linalg.norm(g_clipped))
