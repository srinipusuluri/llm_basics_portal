# 04 · LLM fine-tuning

Focus: adapting a pretrained model to your task: full fine-tuning, instruction data, SFT with loss masking, LoRA, QLoRA, preference tuning (reward models, DPO), evaluation and deployment.

Open the live lessons at **https://srinipusuluri.github.io/llm_basics_portal/** and pick lessons 34-45 in the sidebar.

| # | Lesson | File | Runs in |
|---|---|---|---|
| 34 | When to fine-tune (and when not to) | [`04_01_when_to_fine_tune.py`](04_01_when_to_fine_tune.py) | browser |
| 35 | Transfer learning and full fine-tuning | [`04_02_full_fine_tuning.py`](04_02_full_fine_tuning.py) | browser |
| 36 | Instruction datasets and formatting | [`04_03_instruction_datasets.py`](04_03_instruction_datasets.py) | browser + Colab |
| 37 | Supervised fine-tuning with loss masking | [`04_04_sft_with_loss_masking.py`](04_04_sft_with_loss_masking.py) | browser + Colab |
| 38 | Catastrophic forgetting and data mixing | [`04_05_catastrophic_forgetting.py`](04_05_catastrophic_forgetting.py) | browser |
| 39 | LoRA from scratch | [`04_06_lora_from_scratch.py`](04_06_lora_from_scratch.py) | browser + Colab |
| 40 | QLoRA: fine-tuning on a quantized base | [`04_07_qlora.py`](04_07_qlora.py) | browser + Colab |
| 41 | Other PEFT methods: prompt tuning and adapters | [`04_08_peft_family.py`](04_08_peft_family.py) | browser |
| 42 | Preference data and reward models | [`04_09_reward_models.py`](04_09_reward_models.py) | browser |
| 43 | DPO: preference tuning without a reward model | [`04_10_dpo_from_scratch.py`](04_10_dpo_from_scratch.py) | browser + Colab |
| 44 | Evaluating fine-tuned models | [`04_11_evaluating_fine_tuned_models.py`](04_11_evaluating_fine_tuned_models.py) | browser |
| 45 | Merging and deploying adapters | [`04_12_merge_and_deploy_adapters.py`](04_12_merge_and_deploy_adapters.py) | browser + Colab |

## How to run these files

- **In the browser:** open the portal, choose the lesson, press **Run this code**. Nothing to install.
- **On your computer:** from the repository folder run `pip install -r requirements.txt`, then `python 04_llm_fine_tuning/<file>.py`.
- **In Google Colab:** press **Open in Colab** on the lesson (the code is copied for you), paste it into a cell and press Shift+Enter.
- **Real-world versions and Colab labs** use Hugging Face libraries: `pip install -r requirements-hf.txt`, preferably on a GPU.
