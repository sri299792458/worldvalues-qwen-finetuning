import pandas as pd
import json
import torch
import copy
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
from dataclasses import dataclass
from typing import Any, Dict, List
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
# Configuration
model_name = "Qwen/Qwen3-8B"
data_dir = "WorldValuesBench"
output_dir = "./qwen3_finetuned_1"
lora_output_dir = "./qwen3_lora_adapter_1"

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
    num_train_epochs=2,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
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

@dataclass
class CustomDataCollator:
    """Custom data collator that properly handles padding for causal LM"""
    tokenizer: Any
    pad_to_multiple_of: int = 8
    
    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        # Find max length in this batch
        max_length = max(len(feature["input_ids"]) for feature in features)
        
        # Round up to multiple of pad_to_multiple_of
        if self.pad_to_multiple_of > 0:
            max_length = ((max_length + self.pad_to_multiple_of - 1) // 
                         self.pad_to_multiple_of * self.pad_to_multiple_of)
        
        batch = {
            "input_ids": [],
            "attention_mask": [],
            "labels": []
        }
        
        for feature in features:
            input_ids = feature["input_ids"]
            attention_mask = feature["attention_mask"]
            
            # Calculate padding length
            padding_length = max_length - len(input_ids)
            
            # Pad input_ids and attention_mask
            padded_input_ids = input_ids + [self.tokenizer.pad_token_id] * padding_length
            padded_attention_mask = attention_mask + [0] * padding_length
            
            # Pad labels (use -100 for padding tokens so they're ignored in loss)
            padded_labels = input_ids + [-100] * padding_length
            
            batch["input_ids"].append(padded_input_ids)
            batch["attention_mask"].append(padded_attention_mask)
            batch["labels"].append(padded_labels)
        
        # Convert to tensors
        batch = {
            "input_ids": torch.tensor(batch["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(batch["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(batch["labels"], dtype=torch.long)
        }
        
        return batch


def prepare_training_data():
    """Load bootstrapped training data"""
    print("Loading bootstrapped data...")
    
    with open("bootstrapped_training_data_1.json", "r") as f:
        bootstrapped_data = json.load(f)
    
    print(f"Loaded {len(bootstrapped_data)} bootstrapped examples")
    
    # Format for training
    training_examples = []
    for item in bootstrapped_data:
        messages = item['messages']
        # Convert to chat format matching the exact bootstrapping format
        formatted_text = ""
        for msg in messages:
            role = msg['role']
            content = msg['content']
            if role == 'system':
                formatted_text += f"<|im_start|>system\n{content}\n<|im_end|>\n"
            elif role == 'user':
                formatted_text += f"<|im_start|>user\n{content}\n<|im_end|>\n"
            elif role == 'assistant':
                formatted_text += f"<|im_start|>assistant\n{content}<|im_end|>"
        
        training_examples.append({
            'text': formatted_text,
            'question_id': item.get('question_id', ''),
            'participant_id': item.get('participant_id', '')
        })
    
    return training_examples


def main():
    print("="*50)
    print("Fine-tuning Qwen3-8B with LoRA")
    print("="*50)
    
    # Prepare training data
    training_data = prepare_training_data()
    print(f"\nPrepared {len(training_data)} training examples")
    
    # Load tokenizer FIRST
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, 
        trust_remote_code=True,
        use_fast=True
    )
    
    # Set padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    tokenizer.padding_side = "right"
    
    print(f"Tokenizer loaded. Vocab size: {len(tokenizer)}")
    print(f"Pad token ID: {tokenizer.pad_token_id}")
    
    # Tokenize all data
    print("\nTokenizing all examples...")
    tokenized_examples = []
    for i, example in enumerate(training_data):
        if i % 100 == 0 and i > 0:
            print(f"  Tokenized {i}/{len(training_data)} examples")
        
        # Tokenize
        encoded = tokenizer(
            example['text'],
            truncation=True,
            max_length=1024,
            padding=False,
            return_tensors=None,
            add_special_tokens=False  # We already have the special tokens in the text
        )
        
        # Create the example dict - store as lists
        tokenized_examples.append({
            'input_ids': encoded['input_ids'],
            'attention_mask': encoded['attention_mask'],
        })
    
    print(f"Tokenization complete. Total: {len(tokenized_examples)} examples")
    
    # Create dataset
    train_dataset = Dataset.from_list(tokenized_examples)
    print(f"Dataset created with {len(train_dataset)} examples")
    
    # Load model
    print("\nLoading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # Prepare model for training BEFORE adding LoRA
    print("Preparing model for k-bit training...")
    model = prepare_model_for_kbit_training(model)
    
    # Enable gradient checkpointing
    model.gradient_checkpointing_enable()
    
    # Disable cache for training
    model.config.use_cache = False
    
    # Add LoRA adapters
    print("Adding LoRA adapters...")
    model = get_peft_model(model, lora_config)
    
    # Explicitly enable training mode for LoRA adapters
    model.train()
    for name, param in model.named_parameters():
        if 'lora' in name.lower():
            param.requires_grad = True
    
    model.print_trainable_parameters()
    
    # Verify trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nVerifying trainable parameters: {trainable_params:,}")
    if trainable_params == 0:
        raise ValueError("No trainable parameters found! Something is wrong with LoRA setup.")
    
    # Custom data collator
    print("\nSetting up custom data collator...")
    data_collator = CustomDataCollator(
        tokenizer=tokenizer,
        pad_to_multiple_of=8
    )
    
    # Test collation
    print("\nTesting data collation...")
    try:
        test_samples = [train_dataset[i] for i in range(min(2, len(train_dataset)))]
        print(f"  Sample 0 - input_ids length: {len(test_samples[0]['input_ids'])}")
        print(f"  Sample 1 - input_ids length: {len(test_samples[1]['input_ids'])}")
        
        test_batch = data_collator(test_samples)
        print(f"  ✓ Collation successful!")
        print(f"  Batch input_ids shape: {test_batch['input_ids'].shape}")
        print(f"  Batch attention_mask shape: {test_batch['attention_mask'].shape}")
        print(f"  Batch labels shape: {test_batch['labels'].shape}")
    except Exception as e:
        print(f"  ✗ Collation failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Initialize trainer
    print("\nInitializing trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )
    
    # Train
    print("\n" + "="*50)
    print("Starting training...")
    print("="*50)
    trainer.train()
    
    # Save the fine-tuned model
    print(f"\n{'='*50}")
    print(f"Saving LoRA adapter to {lora_output_dir}...")
    model.save_pretrained(lora_output_dir)
    tokenizer.save_pretrained(lora_output_dir)
    
    print("\n" + "="*50)
    print("Training complete!")
    print(f"LoRA adapter saved to: {lora_output_dir}")
    print("="*50)
    
   # Save training info
    training_info = {
        'model_name': model_name,
        'num_training_examples': len(training_data),
        'lora_config': {
            'r': lora_config.r,
            'lora_alpha': lora_config.lora_alpha,
            'target_modules': list(lora_config.target_modules),  # Convert to list for JSON
            'lora_dropout': lora_config.lora_dropout
        },
        'training_args': {
            'num_epochs': training_args.num_train_epochs,
            'learning_rate': training_args.learning_rate,
            'batch_size': training_args.per_device_train_batch_size,
            'gradient_accumulation_steps': training_args.gradient_accumulation_steps,
            'effective_batch_size': training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps
        }
    }

    with open(f"{lora_output_dir}/training_info.json", "w") as f:
        json.dump(training_info, f, indent=2)

    print(f"\nTraining info saved to: {lora_output_dir}/training_info.json")


if __name__ == "__main__":
    main()