import pandas as pd
import json
import torch
import random
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
import os

# Configuration
model_name = "Qwen/Qwen3-8B"
data_dir = "WorldValuesBench"
output_dir = "./qwen3_finetuned_direct"
lora_output_dir = "./qwen3_lora_direct"

# LoRA Configuration
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Training Configuration
training_args = TrainingArguments(
    output_dir=output_dir,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    warmup_steps=100,
    logging_steps=10,
    save_steps=200,
    save_total_limit=3,
    bf16=True,
    optim="adamw_torch",
    lr_scheduler_type="cosine",
    report_to="none",
    gradient_checkpointing=True,
    max_grad_norm=0.3,
)

def create_persona(demographic_row):
    """Create persona description from demographics"""
    def get_demo(key, default=''):
        try:
            val = demographic_row.get(key, default) if hasattr(demographic_row, 'get') else demographic_row[key]
            return val if pd.notna(val) else default
        except:
            return default
    
    gender = get_demo('Q260')
    age = get_demo('Q262')
    occupation = get_demo('Q281')
    education = get_demo('Q275')
    employment_status = get_demo('Q279')
    marital_status = get_demo('Q273')
    children = get_demo('Q274')
    country = get_demo('B_COUNTRY')
    urban_rural = get_demo('H_URBRURAL').lower() if get_demo('H_URBRURAL') else ''
    social_class = get_demo('Q287')
    religion = get_demo('Q289')
    
    persona_parts = []
    if age and gender and occupation:
        persona_parts.append(f"A {age}-year-old {gender.lower()} working as a {occupation.lower()}")
    elif age and gender:
        persona_parts.append(f"A {age}-year-old {gender.lower()}")
    
    if country and urban_rural:
        persona_parts.append(f"in {country}, living in an {urban_rural} area")
    elif country:
        persona_parts.append(f"in {country}")
    
    if education:
        persona_parts.append(f"with {education.lower()}")
    
    marital_children = []
    if marital_status:
        marital_children.append(marital_status.lower())
    if children:
        marital_children.append(f"with {children.lower()}")
    if marital_children:
        persona_parts.append(", ".join(marital_children))
    
    if employment_status and "full time" in str(employment_status).lower():
        persona_parts.append("working full-time")
    elif employment_status:
        persona_parts.append(f"employment status: {employment_status.lower()}")
    
    if social_class:
        persona_parts.append(f"identifying as {social_class.lower()}")
    
    if religion and religion not in ['Not asked', 'Missing']:
        persona_parts.append(f"and practicing {religion}")
    
    return ". ".join(persona_parts) + "."

def prepare_training_data(sample_size=30000):
    """Prepare direct training data (no reasoning)"""
    print("Loading data...")
    random.seed(42)
    
    # Load train split
    train_value_qa = pd.read_csv(f"{data_dir}/WorldValuesBench/train/train_value_qa.tsv", sep="\t")
    train_demographic_qa = pd.read_csv(f"{data_dir}/WorldValuesBench/train/train_demographic_qa.tsv", sep="\t")
    
    with open("WorldValuesBench/dataset_construction/question_metadata.json", "r") as f:
        question_metadata = json.load(f)
    
    # Sample training examples
    question_cols = [col for col in train_value_qa.columns if col != 'D_INTERVIEW']
    train_samples = []
    
    for idx, row in train_value_qa.iterrows():
        participant_id = row['D_INTERVIEW']
        for q_col in question_cols:
            if pd.notna(row[q_col]):
                train_samples.append({
                    'D_INTERVIEW': participant_id,
                    'Question': q_col,
                    'SCORE': int(row[q_col])
                })
    
    print(f"Total samples: {len(train_samples)}")
    train_samples = random.sample(train_samples, min(sample_size, len(train_samples)))
    print(f"Sampled: {len(train_samples)}")
    
    # Format training examples
    training_examples = []
    for sample in train_samples:
        participant_id = sample['D_INTERVIEW']
        question_id = sample['Question']
        true_score = sample['SCORE']
        
        # Get demographics
        demographic_row = train_demographic_qa[train_demographic_qa['D_INTERVIEW'] == participant_id].iloc[0]
        persona = create_persona(demographic_row)
        question_text = question_metadata[question_id]['question']
        
        # Simple format: persona + question → Score: X
        formatted_text = f"""<|im_start|>system
You are {persona}
<|im_end|>
<|im_start|>user
{question_text}
<|im_end|>
<|im_start|>assistant
Score: {true_score}<|im_end|>"""
        
        training_examples.append({'text': formatted_text})
    
    print(f"Prepared {len(training_examples)} training examples")
    return training_examples

def main():
    print("="*50)
    print("Direct Fine-tuning (No Reasoning)")
    print("="*50)
    
    # Prepare data
    training_data = prepare_training_data()
    train_dataset = Dataset.from_list(training_data)
    
    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    
    # Tokenize
    print("Tokenizing...")
    def tokenize_function(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            max_length=1024,
            padding=False
        )
    
    tokenized_dataset = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=train_dataset.column_names
    )
    
    # Load model
    print("\nLoading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    
    # Add LoRA
    print("Adding LoRA...")
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )
    
    # Train
    print("\nStarting training...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )
    
    trainer.train()
    
    # Save
    print(f"\nSaving to {lora_output_dir}...")
    model.save_pretrained(lora_output_dir)
    tokenizer.save_pretrained(lora_output_dir)
    
    print("\nDone!")

if __name__ == "__main__":
    main()