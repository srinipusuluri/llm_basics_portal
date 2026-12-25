# 01 · LLM basics

Focus: the building blocks inside every LLM: tokens, embeddings, positions, attention and the Transformer block.

Open the live lessons at **https://srinipusuluri.github.io/llm_basics_portal/** and pick lessons 4-13 in the sidebar.

| # | Lesson | File | Runs in |
|---|---|---|---|
| 4 | What is an LLM? | [`01_01_what_is_an_llm.py`](01_01_what_is_an_llm.py) | browser + Colab |
| 5 | Tokens and tokenization | [`01_02_tokens_and_tokenization.py`](01_02_tokens_and_tokenization.py) | browser + Colab |
| 6 | Build a BPE tokenizer from scratch | [`01_03_build_a_bpe_tokenizer.py`](01_03_build_a_bpe_tokenizer.py) | browser |
| 7 | Embeddings: tokens become vectors | [`01_04_embeddings_and_similarity.py`](01_04_embeddings_and_similarity.py) | browser + Colab |
| 8 | Positional encoding: where is each token? | [`01_05_positional_encoding.py`](01_05_positional_encoding.py) | browser |
| 9 | Self-attention from scratch | [`01_06_self_attention.py`](01_06_self_attention.py) | browser |
| 10 | Causal mask and multi-head attention | [`01_07_causal_mask_and_multihead.py`](01_07_causal_mask_and_multihead.py) | browser |
| 11 | The Transformer block | [`01_08_transformer_block.py`](01_08_transformer_block.py) | browser + Colab |
| 12 | Parameters and model size | [`01_09_parameters_and_model_size.py`](01_09_parameters_and_model_size.py) | browser + Colab |
| 13 | Context window and token budget | [`01_10_context_window.py`](01_10_context_window.py) | browser |

## How to run these files

- **In the browser:** open the portal, choose the lesson, press **Run this code**. Nothing to install.
- **On your computer:** from the repository folder run `pip install -r requirements.txt`, then `python 01_llm_basics/<file>.py`.
- **In Google Colab:** press **Open in Colab** on the lesson (the code is copied for you), paste it into a cell and press Shift+Enter.
- **Real-world versions and Colab labs** use Hugging Face libraries: `pip install -r requirements-hf.txt`, preferably on a GPU.
