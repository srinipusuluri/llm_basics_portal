# 02 · LLM training

Focus: how a model learns: data, next-token targets, loss, gradients, optimizers, and training a real (tiny) language model from scratch.

Open the live lessons at **https://srinipusuluri.github.io/llm_basics_portal/** and pick lessons 14-23 in the sidebar.

| # | Lesson | File | Runs in |
|---|---|---|---|
| 14 | The training lifecycle | [`02_01_training_lifecycle.py`](02_01_training_lifecycle.py) | browser |
| 15 | Preparing the dataset | [`02_02_preparing_the_dataset.py`](02_02_preparing_the_dataset.py) | browser |
| 16 | Inputs and shifted targets | [`02_03_inputs_and_targets.py`](02_03_inputs_and_targets.py) | browser |
| 17 | Cross-entropy loss and perplexity | [`02_04_cross_entropy_and_perplexity.py`](02_04_cross_entropy_and_perplexity.py) | browser |
| 18 | Gradients and gradient descent | [`02_05_gradient_descent.py`](02_05_gradient_descent.py) | browser |
| 19 | Train a bigram language model | [`02_06_train_a_bigram_model.py`](02_06_train_a_bigram_model.py) | browser |
| 20 | Train a tiny neural language model | [`02_07_train_a_neural_lm.py`](02_07_train_a_neural_lm.py) | browser + Colab |
| 21 | Optimizers and learning-rate schedules | [`02_08_optimizers_and_schedules.py`](02_08_optimizers_and_schedules.py) | browser |
| 22 | Validation, overfitting and checkpoints | [`02_09_overfitting_and_validation.py`](02_09_overfitting_and_validation.py) | browser |
| 23 | Scaling laws, compute and GPUs | [`02_10_scaling_and_compute.py`](02_10_scaling_and_compute.py) | browser |

## How to run these files

- **In the browser:** open the portal, choose the lesson, press **Run this code**. Nothing to install.
- **On your computer:** from the repository folder run `pip install -r requirements.txt`, then `python 02_llm_training/<file>.py`.
- **In Google Colab:** press **Open in Colab** on the lesson (the code is copied for you), paste it into a cell and press Shift+Enter.
- **Real-world versions and Colab labs** use Hugging Face libraries: `pip install -r requirements-hf.txt`, preferably on a GPU.
