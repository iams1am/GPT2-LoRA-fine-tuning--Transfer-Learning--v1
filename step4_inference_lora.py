import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "gpt2"
ADAPTER_PATH = "./gpt2-custom-lora-final"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"1. Loading Base Model ({BASE_MODEL}) and Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL).to(DEVICE)

# --- INFERENCE 1: BASE GPT-2 WITHOUT ADAPTER ---
prompt = "Transformers rely on"
input_ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)

print("\n" + "=" * 50)
print("--- TEST 1: RAW GPT-2 OUTPUT ---")
with torch.no_grad():
    raw_output = base_model.generate(
        input_ids,
        max_length=40,
        temperature=0.7,
        top_k=50,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
print(tokenizer.decode(raw_output[0], skip_special_tokens=True))
print("=" * 50)

# --- INFERENCE 2: ATTACH LoRA ADAPTER ---
print("\n2. Snapping LoRA Adapter onto Base Model...")
# PeftModel wraps around the base model and applies the adapter weights
fine_tuned_model = PeftModel.from_pretrained(base_model, ADAPTER_PATH).to(DEVICE)
fine_tuned_model.eval()

print("\n" + "=" * 50)
print("--- TEST 2: FINE-TUNED LoRA GPT-2 OUTPUT ---")
with torch.no_grad():
    lora_output = fine_tuned_model.generate(
        input_ids,
        max_length=40,
        temperature=0.7,
        top_k=50,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
print(tokenizer.decode(lora_output[0], skip_special_tokens=True))
print("=" * 50)