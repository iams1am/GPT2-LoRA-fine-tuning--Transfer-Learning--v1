import torch
from datasets import Dataset
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

MODEL_NAME = "gpt2"
MAX_LENGTH = 128  # Fixed context length chunk size

print("Loading GPT-2 Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# GPT-2 does not have an explicit padding token by default, so we set it to EOS token
tokenizer.pad_token = tokenizer.eos_token

# 1. CREATE A DUMMY CUSTOM DATASET (e.g., AI Facts / Medical Notes / Custom Domain)
raw_data = {
    "text": [
        "Artificial intelligence allows computers to learn from data and improve over time without explicit programming.",
        "Neural networks are inspired by biological brain structures, consisting of interconnected layers of artificial nodes.",
        "Transformers rely on causal self-attention mechanisms to process tokens in parallel across sequences.",
        "Fine-tuning adapts pre-trained large language models to specific downstream tasks with minimal data.",
        "Byte-Pair Encoding tokenizes text into subword chunks, balancing vocabulary size and sequence length effectively."
    ]
}

# Convert Python dictionary into Hugging Face Dataset format
dataset = Dataset.from_dict(raw_data)
print(f"\nRaw Dataset Loaded: {len(dataset)} examples")

# 2. TOKENIZATION FUNCTION
def tokenize_function(examples):
    # Tokenize text, truncate long sequences, and handle padding
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length"
    )

print("Tokenizing dataset in parallel...")
# Map runs tokenization across the entire dataset blazingly fast
tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

# 3. SET UP DATA COLLATOR FOR CAUSAL LANGUAGE MODELING
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False # False = Causal LM (GPT-style next-token prediction), True = Masked LM (BERT-style)
)

# 4. INSPECT A PREPARED BATCH
sample_batch = data_collator([tokenized_dataset[0]])

print("\n" + "=" * 50)
print("--- DATASET PREPARATION SUMMARY ---")
print("Input IDs Shape: ", sample_batch["input_ids"].shape)
print("Labels Shape:    ", sample_batch["labels"].shape)
print("\nSample Token IDs (First 15):")
print(sample_batch["input_ids"][0][:15].tolist())

print("\nSample Labels (First 15, -100 indicates ignored pad tokens):")
print(sample_batch["labels"][0][:15].tolist())
print("=" * 50)