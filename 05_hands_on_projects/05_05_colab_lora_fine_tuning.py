# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 50: Lab B (Colab): LoRA fine-tune a real model
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 50 in the sidebar)
# Run locally: python 05_hands_on_projects/05_05_colab_lora_fine_tuning.py   (needs the Hugging Face stack: pip install -r requirements-hf.txt)
# In Colab keep this line; on your computer run it in a terminal first:
# pip install "transformers<5" peft accelerate torch
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

name = "Qwen/Qwen2.5-0.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).to(device)

data = [("What is a token?", "Great question! A token is a small piece of text the model reads."),
        ("What is an embedding?", "Great question! An embedding is a list of numbers that represents a token."),
        ("What is attention?", "Great question! Attention lets each token look at the tokens before it."),
        ("What is a loss?", "Great question! The loss measures how wrong the model's guesses are."),
        ("What is fine-tuning?", "Great question! Fine-tuning trains a model a little more on your own data."),
        ("What is LoRA?", "Great question! LoRA trains small extra matrices and keeps the base model frozen."),
        ("What is temperature?", "Great question! Temperature controls how random the next token choice is."),
        ("What is a KV cache?", "Great question! The KV cache saves past keys and values so generation is faster.")]

def encode(q, a):
    prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(a + tok.eos_token, add_special_tokens=False)["input_ids"]
    return {"input_ids": torch.tensor(p_ids + a_ids),
            "labels": torch.tensor([-100] * len(p_ids) + a_ids)}     # loss masking
examples = [encode(q, a) for q, a in data]

def ask(q):
    prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt").to(device)
    out = model.generate(**ids, max_new_tokens=40, do_sample=False)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

print("BEFORE:", ask("What is a token?"))

model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                         target_modules="all-linear", task_type="CAUSAL_LM"))
model.print_trainable_parameters()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
model.train()
for epoch in range(4):
    total = 0.0
    for ex in examples:
        out = model(input_ids=ex["input_ids"][None].to(device), labels=ex["labels"][None].to(device))
        out.loss.backward(); opt.step(); opt.zero_grad(); total += out.loss.item()
    print(f"epoch {epoch + 1}: mean loss {total / len(examples):.3f}")
model.eval()

print("AFTER :", ask("What is a token?"))
print("NEW Q :", ask("What is a vocabulary?"))     # a question it never saw
model.save_pretrained("tutor-lora-adapter")          # small adapter folder
merged = model.merge_and_unload()                    # plain model with LoRA folded in
print("adapter saved and merged")
