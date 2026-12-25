# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 18: Gradients and gradient descent
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 18 in the sidebar)
# Run locally: python 02_llm_training/02_05_gradient_descent.py   (needs only NumPy: pip install -r requirements.txt)
import numpy as np

# Part 1: one parameter. Loss L(w) = (w - 3)^2, minimum at w = 3
w, lr = 0.0, 0.1
for step in range(8):
    loss = (w - 3) ** 2
    grad = 2 * (w - 3)               # derivative of the loss
    print(f"step {step}: w = {w:.3f}  loss = {loss:.3f}")
    w = w - lr * grad                # the gradient descent step

# Part 2: the softmax + cross-entropy gradient
def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()

def loss_fn(z, target):
    return -np.log(softmax(z)[target])

z = np.array([1.0, 2.0, 0.5])        # logits
target = 0
analytic = softmax(z) - np.eye(3)[target]          # probs - one_hot

# numerical gradient: nudge each logit a tiny bit
eps = 1e-5
numeric = np.array([(loss_fn(z + eps * np.eye(3)[i], target) -
                     loss_fn(z - eps * np.eye(3)[i], target)) / (2 * eps) for i in range(3)])
print("\nanalytic gradient:", np.round(analytic, 5))
print("numeric gradient :", np.round(numeric, 5))
print("match:", np.allclose(analytic, numeric, atol=1e-6))

# Step the logits and watch P(target) rise
for _ in range(5):
    z -= 1.0 * (softmax(z) - np.eye(3)[target])
print("P(target) after 5 steps:", round(float(softmax(z)[target]), 3))
