<div align="center">

# 🧠 LLM Zero-to-Practice

**An interactive, single-page LLM classroom: learn how Large Language Models work by building small ones yourself.**

### 👉 [srinipusuluri.github.io/llm_basics_portal](https://srinipusuluri.github.io/llm_basics_portal/)

</div>

---

## 📖 About

**LLM Zero-to-Practice** covers LLM basics, training, inference and fine-tuning with hands-on code. Every concept is a short explanation plus a runnable example written in plain Python and NumPy, so it runs in your browser with no install and no GPU. Real-model versions with Hugging Face (`transformers`, `peft`, `trl`) open in Google Colab.

It follows the same classroom layout as [Python Zero-to-Practice](https://srinipusuluri.github.io/python_live_tutor/).

## ✨ Features

| | Feature | What you get |
|---|---|---|
| 🗺️ | **Guided learning path** | 51 lessons in 6 groups, from tokens to QLoRA and DPO. |
| ▶️ | **Run code in your browser** | 48 examples run live with [Pyodide](https://pyodide.org). Edit the code and run it again. |
| 🚀 | **Real-world versions** | Hugging Face snippets for the same ideas, with an Open in Colab button. |
| 🧪 | **Colab labs** | Run a real LLM, LoRA fine-tune it, and QLoRA with TRL on a free GPU. |
| 🐙 | **Code on GitHub** | Every lesson is a `.py` file in this repository, with a README per folder. |
| 📖 | **LLM Terminology tab** | About 60 key terms (token, embedding, attention, LoRA, QLoRA, PEFT…) in one or two lines each, with links to the lessons. |
| 🧠 | **60-question quiz** | 12 questions per track, practice and exam modes, and a PDF certificate. |
| 🌗 | **Themes** | Midnight, ocean, violet and light. |

## 🧭 What you will learn

| # | Track | Lessons | Count | Code folder |
|---|---|---|---|---|
| 00 | Start here | 1-3 | 3 | [`00_start_here`](00_start_here/) |
| 01 | LLM basics | 4-13 | 10 | [`01_llm_basics`](01_llm_basics/) |
| 02 | LLM training | 14-23 | 10 | [`02_llm_training`](02_llm_training/) |
| 03 | LLM inference | 24-33 | 10 | [`03_llm_inference`](03_llm_inference/) |
| 04 | LLM fine-tuning | 34-45 | 12 | [`04_llm_fine_tuning`](04_llm_fine_tuning/) |
| 05 | Hands-on projects | 46-51 | 6 | [`05_hands_on_projects`](05_hands_on_projects/) |
| | **Total** | **1-51** | **51** | |

Highlights: build a BPE tokenizer, self-attention and a Transformer block from scratch; train a bigram model and a neural language model with hand-written backpropagation; implement temperature, top-k/top-p, beam search, a KV cache and int8/int4 quantization; and fine-tune with SFT and loss masking, LoRA, QLoRA, soft prompts, a reward model and DPO.

## 🚀 Run the code on your computer

```bash
git clone https://github.com/srinipusuluri/llm_basics_portal.git
cd llm_basics_portal
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # NumPy only: every browser lesson
python 01_llm_basics/01_06_self_attention.py
pip install -r requirements-hf.txt                     # optional: Hugging Face stack for the Colab labs (GPU recommended)
```

## 📁 Repository layout

- `index.html`: the whole portal (one page, no build step).
- `00_start_here/` to `05_hands_on_projects/`: one `.py` file per lesson and a README per folder.
- `classic/`: the earlier version of this portal.

---

Prepared by [Srini Pusuluri](https://www.linkedin.com/in/pusulurisrinivasa/). © 2026 Srini Pusuluri. Free for personal learning and education; commercial use or paid redistribution is not permitted without written permission.
