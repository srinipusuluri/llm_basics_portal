# 05 · Hands-on projects

Focus: put it all together. Three end-to-end builds that run in the browser, then three real-model labs that open in Google Colab.

Open the live lessons at **https://srinipusuluri.github.io/llm_basics_portal/** and pick lessons 46-51 in the sidebar.

| # | Lesson | File | Runs in |
|---|---|---|---|
| 46 | Project 1: build a mini language model end to end | [`05_01_project_mini_language_model.py`](05_01_project_mini_language_model.py) | browser |
| 47 | Project 2: fine-tune a tutor bot with LoRA | [`05_02_project_tutor_bot_with_lora.py`](05_02_project_tutor_bot_with_lora.py) | browser |
| 48 | Project 3: simulate an LLM inference server | [`05_03_project_inference_server.py`](05_03_project_inference_server.py) | browser |
| 49 | Lab A (Colab): run a real LLM | [`05_04_colab_real_model_inference.py`](05_04_colab_real_model_inference.py) | Colab lab |
| 50 | Lab B (Colab): LoRA fine-tune a real model | [`05_05_colab_lora_fine_tuning.py`](05_05_colab_lora_fine_tuning.py) | Colab lab |
| 51 | Lab C (Colab, GPU): QLoRA with TRL | [`05_06_colab_qlora_fine_tuning.py`](05_06_colab_qlora_fine_tuning.py) | Colab lab |

## How to run these files

- **In the browser:** open the portal, choose the lesson, press **Run this code**. Nothing to install.
- **On your computer:** from the repository folder run `pip install -r requirements.txt`, then `python 05_hands_on_projects/<file>.py`.
- **In Google Colab:** press **Open in Colab** on the lesson (the code is copied for you), paste it into a cell and press Shift+Enter.
- **Real-world versions and Colab labs** use Hugging Face libraries: `pip install -r requirements-hf.txt`, preferably on a GPU.
