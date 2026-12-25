# 03 · LLM inference

Focus: how a trained model produces text: the generation loop, decoding strategies, KV cache, quantization, serving speed and prompts.

Open the live lessons at **https://srinipusuluri.github.io/llm_basics_portal/** and pick lessons 24-33 in the sidebar.

| # | Lesson | File | Runs in |
|---|---|---|---|
| 24 | The generation loop | [`03_01_the_generation_loop.py`](03_01_the_generation_loop.py) | browser |
| 25 | Greedy decoding vs sampling | [`03_02_greedy_vs_sampling.py`](03_02_greedy_vs_sampling.py) | browser |
| 26 | Temperature | [`03_03_temperature.py`](03_03_temperature.py) | browser |
| 27 | Top-k and top-p (nucleus) sampling | [`03_04_top_k_and_top_p.py`](03_04_top_k_and_top_p.py) | browser + Colab |
| 28 | Repetition penalty, stop sequences and limits | [`03_05_repetition_and_stopping.py`](03_05_repetition_and_stopping.py) | browser |
| 29 | Beam search | [`03_06_beam_search.py`](03_06_beam_search.py) | browser |
| 30 | KV cache: why generation can be fast | [`03_07_kv_cache.py`](03_07_kv_cache.py) | browser |
| 31 | Quantization: smaller and faster models | [`03_08_quantization.py`](03_08_quantization.py) | browser + Colab |
| 32 | Latency, throughput and batching | [`03_09_latency_and_throughput.py`](03_09_latency_and_throughput.py) | browser |
| 33 | Prompts and chat templates | [`03_10_prompts_and_chat_templates.py`](03_10_prompts_and_chat_templates.py) | browser + Colab |

## How to run these files

- **In the browser:** open the portal, choose the lesson, press **Run this code**. Nothing to install.
- **On your computer:** from the repository folder run `pip install -r requirements.txt`, then `python 03_llm_inference/<file>.py`.
- **In Google Colab:** press **Open in Colab** on the lesson (the code is copied for you), paste it into a cell and press Shift+Enter.
- **Real-world versions and Colab labs** use Hugging Face libraries: `pip install -r requirements-hf.txt`, preferably on a GPU.
