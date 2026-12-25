# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 49: Lab A (Colab): run a real LLM
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 49 in the sidebar)
# Run locally: python 05_hands_on_projects/05_04_colab_real_model_inference.py   (needs the Hugging Face stack: pip install -r requirements-hf.txt)
# In Colab keep this line; on your computer run it in a terminal first:
# pip install "transformers<5" accelerate torch
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto", device_map="auto")

# 1. tokenizer
text = "Fine-tuning adapts a pretrained model."
print("tokens:", tok.tokenize(text))
print("ids   :", tok.encode(text))

# 2. model size and shape
cfg = model.config
print(f"{cfg.num_hidden_layers} layers, {cfg.num_attention_heads} heads, width {cfg.hidden_size}")
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters")

# 3. chat template
messages = [{"role": "system", "content": "You are a concise AI tutor."},
            {"role": "user", "content": "Explain attention in two sentences."}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)

# 4. greedy vs sampling
for label, kwargs in [("greedy", dict(do_sample=False)),
                      ("sampled", dict(do_sample=True, temperature=0.7, top_p=0.9))]:
    out = model.generate(**inputs, max_new_tokens=80, **kwargs)
    print(f"\n--- {label} ---")
    print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))

# 5. next-token probabilities
ids = tok("The capital of France is", return_tensors="pt").to(model.device)
with torch.no_grad():
    logits = model(**ids).logits[0, -1]
probs = torch.softmax(logits.float(), dim=-1)
top = torch.topk(probs, 5)
for p, i in zip(top.values, top.indices):
    print(f"{tok.decode(int(i))!r:12} {float(p):.3f}")
