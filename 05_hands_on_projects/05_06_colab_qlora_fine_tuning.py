# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 51: Lab C (Colab, GPU): QLoRA with TRL
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 51 in the sidebar)
# Run locally: python 05_hands_on_projects/05_06_colab_qlora_fine_tuning.py   (needs the Hugging Face stack: pip install -r requirements-hf.txt)
# In Colab keep this line; on your computer run it in a terminal first:
# pip install "transformers<5" peft trl accelerate bitsandbytes datasets
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

name = "Qwen/Qwen2.5-0.5B-Instruct"
bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8   # T4 -> float16
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map="auto")

qa = [("What is a token?", "A token is a small piece of text the model reads."),
      ("What is LoRA?", "LoRA trains small low-rank matrices on top of a frozen model."),
      ("What is QLoRA?", "QLoRA trains LoRA adapters on a 4-bit quantized base model."),
      ("What is DPO?", "DPO tunes a model directly from pairs of preferred and rejected answers.")] * 8
ds = Dataset.from_list([{"prompt": [{"role": "system", "content": "You are a concise AI tutor."},
                                    {"role": "user", "content": q}],
                         "completion": [{"role": "assistant", "content": a}]} for q, a in qa])

args = SFTConfig(output_dir="qlora-tutor", num_train_epochs=2, per_device_train_batch_size=4,
                 learning_rate=2e-4, logging_steps=4, report_to=[], bf16=bf16, fp16=not bf16)
trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok,
                     peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
trainer.model.print_trainable_parameters()
trainer.train()

msgs = [{"role": "user", "content": "What is QLoRA?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(trainer.model.device)
out = trainer.model.generate(input_ids=ids, max_new_tokens=40, do_sample=False)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
