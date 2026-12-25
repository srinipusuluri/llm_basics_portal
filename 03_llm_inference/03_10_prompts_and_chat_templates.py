# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 33: Prompts and chat templates
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 33 in the sidebar)
# Run locally: python 03_llm_inference/03_10_prompts_and_chat_templates.py   (needs only NumPy: pip install -r requirements.txt)
messages = [
    {"role": "system", "content": "You are a friendly AI tutor. Answer in one sentence."},
    {"role": "user", "content": "What is a token?"},
    {"role": "assistant", "content": "A token is a small piece of text, like a word or part of a word."},
    {"role": "user", "content": "What is an embedding?"},
]

# A ChatML-style template, the format used by several open models
def apply_chat_template(messages, add_generation_prompt=True):
    out = ""
    for m in messages:
        out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    if add_generation_prompt:
        out += "<|im_start|>assistant\n"          # the model continues from here
    return out

prompt = apply_chat_template(messages)
print(prompt)
print("approximate tokens:", round(len(prompt) / 4))

# A few-shot prompt for a classification task
few_shot = """Classify the sentiment as positive or negative.
Review: The course was clear and fun. -> positive
Review: The videos kept freezing. -> negative
Review: I finally understand attention! ->"""
print("\n" + few_shot)


# ----------------------------------------------------------------------
# REAL-WORLD VERSION (run in Google Colab or with requirements-hf.txt installed)
# # Real-world version: every model ships its own chat template
# pip install "transformers<5"
# from transformers import AutoTokenizer
# tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
# messages = [{"role": "system", "content": "You are a helpful tutor."},
#             {"role": "user", "content": "What is a token?"}]
# print(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
