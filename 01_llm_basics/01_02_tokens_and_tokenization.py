# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 5: Tokens and tokenization
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 5 in the sidebar)
# Run locally: python 01_llm_basics/01_02_tokens_and_tokenization.py   (needs only NumPy: pip install -r requirements.txt)
text = "the model learns the meaning of tokens"

# 1. Character-level tokenizer
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}           # string -> id
itos = {i: ch for ch, i in stoi.items()}               # id -> string
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
ids = encode("the model")
print("char vocab size:", len(chars))
print("encode('the model') ->", ids)
print("decode back       ->", decode(ids))

# 2. Word-level tokenizer, with an <unk> token for unknown words
vocab = ["<unk>"] + sorted(set(text.split()))
w2i = {w: i for i, w in enumerate(vocab)}
def word_encode(s):
    return [w2i.get(w, 0) for w in s.split()]
print("\nword vocab:", vocab)
print("encode('the model learns zebra') ->", word_encode("the model learns zebra"))

# 3. Compare sequence lengths
sentence = "tokens are the atoms of language models"
print("\nlength in characters:", len(sentence))
print("length in words     :", len(sentence.split()))
print("rule-of-thumb tokens:", round(len(sentence) / 4))


# ----------------------------------------------------------------------
# REAL-WORLD VERSION (run in Google Colab or with requirements-hf.txt installed)
# # Real-world version: a real subword (BPE) tokenizer
# pip install "transformers<5"
# from transformers import AutoTokenizer
# tok = AutoTokenizer.from_pretrained("gpt2")
# text = "Fine-tuning language models is fun!"
# print(tok.tokenize(text))
# print(tok.encode(text))
# print("vocabulary size:", tok.vocab_size)
