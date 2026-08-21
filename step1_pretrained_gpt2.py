import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Define model checkpoint (124M parameter version of GPT-2)
MODEL_NAME = "gpt2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading {MODEL_NAME} tokenizer and model onto {DEVICE.upper()}...")

# 1. Load the Byte-Pair Encoding (BPE) Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# 2. Load the Pre-trained Causal LM Architecture & Weights
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)

print("Model loaded successfully!\n")

# ---- DEMO 1: SUBWORD TOKENIZATION (BPE) IN ACTION ----
prompt = "Artificial Intelligence will change the world by"

# Encode converts string into Token IDs
input_ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)

print("--- TOKENIZER BREAKDOWN ---")
print("Raw Prompt:", prompt)
print("Token IDs Tensor Shape:", input_ids.shape)
print("Token IDs List:", input_ids[0].tolist())
# Decode each token ID individually to see how BPE splits text
tokens = [tokenizer.decode([token_id]) for token_id in input_ids[0]]
print("Subword Tokens:", tokens)
print("-" * 50)

# --- DEMO 2: TEXT GENERATION ---
print("\n--- GENERATING TEXT ---")

# Set model to evaluation mode
model.eval()

with torch.no_grad():
    output_ids = model.generate(
        input_ids,
        max_length=60,          # Maximum sequence length
        temperature=0.7,        # Randomness control
        top_k=50,               # Top-K sampling (limits choices to top 50 likely tokens)
        top_p=0.95,             # Top-P / Nucleus sampling (cumulative probability cutoff)
        do_sample=True,         # Enable sampling instead of deterministic greedy decoding
        pad_token_id=tokenizer.eos_token_id
    )

generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
print(generated_text)
print("-" * 50)
