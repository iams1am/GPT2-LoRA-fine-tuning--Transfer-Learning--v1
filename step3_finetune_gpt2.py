import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    DataCollatorForLanguageModeling, 
    TrainingArguments, 
    Trainer
)
from peft import LoraConfig, get_peft_model, TaskType

MODEL_NAME = "gpt2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("1. Loading Tokenizer and Model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

# Load the base model
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)

# --- THE LoRA MAGIC ---
print("2. Injecting LoRA Adapters...")
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,               # Rank of the adapter matrix (lower = fewer parameters)
    lora_alpha=32,     # Scaling factor
    lora_dropout=0.05, # Dropout for regularization
    target_modules=["c_attn"] # Target the Attention layers in GPT-2
)

# Wrap the base model with the LoRA adapters
model = get_peft_model(model, lora_config)
model.print_trainable_parameters() # This will show you how much memory you are saving!

# --- DATA PREPARATION ---
print("\n3. Preparing Dataset...")
raw_data = {
    "text": [
        "Artificial intelligence allows computers to learn from data and improve over time without explicit programming.",
        "Neural networks are inspired by biological brain structures, consisting of interconnected layers of artificial nodes.",
        "Transformers rely on causal self-attention mechanisms to process tokens in parallel across sequences.",
        "Fine-tuning adapts pre-trained large language models to specific downstream tasks with minimal data.",
        "Byte-Pair Encoding tokenizes text into subword chunks, balancing vocabulary size and sequence length effectively."
    ] * 20 # Multiply by 20 to artificially create 100 examples for the Trainer
}

dataset = Dataset.from_dict(raw_data)

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=64, padding="max_length")

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# --- TRAINING CONFIGURATION ---
print("\n4. Initializing Trainer...")
training_args = TrainingArguments(
    output_dir="./gpt2-custom-lora",
    per_device_train_batch_size=4,
    learning_rate=2e-4,
    num_train_epochs=5,
    logging_steps=10,
    save_strategy="epoch",
    fp16=torch.cuda.is_available(), # Use Mixed Precision if on GPU to save even more VRAM!
    report_to="none" # Disables external logging tools like WandB
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

# --- EXECUTE TRAINING ---
print("\n5. Beginning Fine-Tuning Process...")
trainer.train()

print("\n6. Saving the Fine-Tuned LoRA Adapter...")
trainer.model.save_pretrained("./gpt2-custom-lora-final")
print("Done! The custom adapter is saved in the './gpt2-custom-lora-final' directory.")