# mat-496-project
This repository contains a complete PyTorch implementation of a Generative Pre-trained Transformer (GPT) model, built entirely from scratch. It demonstrates the full lifecycle of a Large Language Model (LLM), starting from constructing the underlying Transformer architecture to pre-training it on a raw text data, and finally fine-tuning it for a  classification task (Spam Detection).

# Repository Structure
* **`training_code.ipynb`**
  * Implements the core components of the transformer model (`MultiHeadAttention`, `TransformerBlock`, `GPTModel`).
  * Downloads classic literature from Project Gutenberg to create a custom training corpus.
  * Details the tokenization process and creates a custom PyTorch `Dataset` (`GPTDatasetV1`).
  * Contains the pre-training loop for language modeling.

* **`finetuning_code.ipynb`**
  * Prepares a Spam/Ham classification dataset using the Hugging Face `datasets` library.
  * Loads pre-trained OpenAI GPT-2 (124M) weights via `safetensors`.
  * Contains the fine-tuning training loop, tracking Training, Validation, and Test accuracies.
  * Includes functions to plot and visualize training and validation loss curves.
