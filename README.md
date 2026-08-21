# Parameter-Efficient Fine-Tuning (PEFT) of GPT-2 with LoRA



This repository demonstrates transfer learning and Parameter-Efficient Fine-Tuning (PEFT) on a 124M-parameter pre-trained GPT-2 model using Hugging Face `transformers`, `datasets`, and `peft` on a budget constrained machine Nvidia MX330 GPU 2GB VRAM.



## Key Features & Techniques

* **Pre-trained Architecture:** GPT-2 (124 Million parameters) with Byte-Pair Encoding (BPE) subword tokenization.

* **LoRA (Low-Rank Adaptation):** Frozen base model weights while injecting trainable rank-8 ($r=8$) adapter matrices into `c_attn` attention projection layers.

* **Efficiency Gains:** Fine-tuned only **294,912** parameters (**0.236%** of total parameters), dramatically lowering VRAM usage and training time (~37 seconds on CUDA).

* **Domain Adaptation:** Demonstrated measurable behavior shift from generic text completion to a specialized artificial intelligence / machine learning domain.



## Project Structure

* `step1_pretrained_gpt2.py` - Inspect BPE tokenization and raw GPT-2 generation.

* `step2_prepare_dataset.py` - Tokenize custom dataset with padding and label alignment.

* `step3_finetune_gpt2.py` - Train LoRA adapters using Hugging Face `Trainer`.

* `step4_inference_lora.py` - Compare side-by-side outputs of raw vs. fine-tuned adapter models.



## How to Run

1. Install dependencies: `pip install transformers datasets peft accelerate`

2. Train the LoRA adapter: `python step3_finetune_gpt2.py`

3. Test generation: `python step4_inference_lora.py`

