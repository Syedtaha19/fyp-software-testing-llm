#!/usr/bin/env python3
"""Model training script using QLoRA fine-tuning."""

import gc
import torch
from datasets import load_from_disk, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    set_seed
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer
from config import get_config

config = get_config()

print("=" * 80)
print("CLEARING GPU MEMORY")
print("=" * 80)
gc.collect()
torch.cuda.empty_cache()
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
    print(f"✓ GPU memory cleared")
    print(f"  - Device: {torch.cuda.get_device_name(0)}")
    print(f"  - Available memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print()

set_seed(config["dataset"]["random_seed"])

MODEL_NAME = config["paths"]["model_name"]
DATA_DIR = config["paths"]["data_dir"]
OUTPUT_DIR = config["paths"]["output_dir"]
FINAL_ADAPTER_DIR = config["paths"]["final_adapter_dir"]

print("=" * 80)
print("MODEL TRAINING - 50K Random Sample")
print("=" * 80)
print(f"Model: {MODEL_NAME}")
print(f"Dataset: {DATA_DIR}")
print(f"Strategy: Random 50K samples + LoRA (r=32, α=64) for 2.0 epochs")
print(f"Hardware: RTX 3090 with BF16/FP16 + gradient checkpointing + TF32")
print("=" * 80 + "\n")

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
print(f"✓ Tokenizer loaded: {MODEL_NAME}")
print(f"  - Vocab size: {len(tokenizer)}")
print(f"  - Pad token: {tokenizer.pad_token}")
print()

print(f"Loading dataset from {DATA_DIR}...")
dataset = load_from_disk(DATA_DIR)
print(f"✓ Dataset loaded successfully")
print(f"  - Train: {len(dataset['train']):,} samples")
print(f"  - Validation: {len(dataset['validation']):,} samples")
print(f"  - Test: {len(dataset['test']):,} samples")
print(f"  - Columns: {dataset['train'].column_names}")
print()

print("=" * 80)
print("RANDOM SAMPLING: Selecting 50,000 samples")
print("=" * 80)

target_train_size = config["dataset"]["target_train_size"]
random_seed = config["dataset"]["random_seed"]

if len(dataset['train']) >= target_train_size:
    train_dataset = dataset['train'].shuffle(seed=random_seed).select(range(target_train_size))
    print(f"✓ Selected {target_train_size:,} random samples from {len(dataset['train']):,}")
else:
    train_dataset = dataset['train']
    print(f"⚠️  Only {len(train_dataset):,} samples available (< {target_train_size:,})")

print(f"✓ Final training set: {len(train_dataset):,} samples")
print()

print("=" * 80)
print("VALIDATION & TEST SPLIT SETUP")
print("=" * 80)

val_target_size = config["dataset"]["val_target_size"]
if len(dataset['validation']) > val_target_size:
    eval_dataset = dataset['validation'].shuffle(seed=random_seed).select(range(val_target_size))
    print(f"✓ Validation capped at {val_target_size:,} samples (from {len(dataset['validation']):,})")
else:
    eval_dataset = dataset['validation']
    print(f"✓ Validation: {len(eval_dataset):,} samples (full size)")

test_dataset = dataset['test']
print(f"✓ Test: {len(test_dataset):,} samples (full size)")
print()

print("=" * 80)
print("FINAL DATASET CONFIGURATION")
print("=" * 80)
print(f"Train used:      {len(train_dataset):,} samples")
print(f"Val used:        {len(eval_dataset):,} samples")
print(f"Test used:       {len(test_dataset):,} samples")
print(f"Total used:      {len(train_dataset) + len(eval_dataset) + len(test_dataset):,} samples")
print(f"Text field:      'text' (chat-formatted)")
print("=" * 80)
print()

print("Verifying dataset integrity...")

assert len(train_dataset) > 0, "❌ FATAL: Train dataset is empty!"
assert len(eval_dataset) > 0, "❌ FATAL: Validation dataset is empty!"
assert len(test_dataset) > 0, "❌ FATAL: Test dataset is empty!"
assert 'text' in train_dataset.column_names, "❌ FATAL: 'text' field not found in dataset!"

print("✓ All dataset splits verified successfully")
print(f"  - Train: {len(train_dataset):,} samples")
print(f"  - Validation: {len(eval_dataset):,} samples")
print(f"  - Test: {len(test_dataset):,} samples")
print()

print("Setting up 4-bit quantization...")

use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

bnb_config = BitsAndBytesConfig(
    load_in_4bit=config["quantization"]["load_in_4bit"],
    bnb_4bit_use_double_quant=config["quantization"]["bnb_4bit_use_double_quant"],
    bnb_4bit_quant_type=config["quantization"]["bnb_4bit_quant_type"],
    bnb_4bit_compute_dtype=compute_dtype
)
print("✓ BitsAndBytes config created (4-bit NF4)")
print(f"  - Compute dtype: {compute_dtype}")
print(f"  - BF16 available: {use_bf16}")
if use_bf16:
    print(f"  - Using BF16 (prioritized for numerical stability)")
else:
    print(f"  - Using FP16 (BF16 not available)")
print()

print(f"Loading model: {MODEL_NAME}")
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
        attn_implementation="flash_attention_2"
    )
    print("  - Using Flash Attention 2")
except (ImportError, ValueError):
    print("  - Flash Attention 2 not available, using eager attention")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
        attn_implementation="eager"
    )
print(f"✓ Model loaded with 4-bit quantization")
print(f"  - Device map: auto")
print(f"  - Dtype: {compute_dtype}")
print()

model.config.use_cache = False
model.config.pretraining_tp = 1
model = prepare_model_for_kbit_training(model)
print("✓ Model prepared for k-bit training")

model.gradient_checkpointing_enable()
print("✓ Gradient checkpointing enabled")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print("✓ TF32 enabled")
print()

print("Configuring LoRA...")
peft_config = LoraConfig(
    r=config["lora"]["r"],
    lora_alpha=config["lora"]["lora_alpha"],
    lora_dropout=config["lora"]["lora_dropout"],
    bias=config["lora"]["bias"],
    task_type=config["lora"]["task_type"],
    target_modules=config["lora"]["target_modules"]
)
print("✓ LoRA config created")
print(f"  - Rank (r): {peft_config.r}")
print(f"  - Alpha: {peft_config.lora_alpha}")
print(f"  - Dropout: {peft_config.lora_dropout}")
print(f"  - Target modules: {peft_config.target_modules}")
print()

print("Setting up training arguments...")
train_cfg = config["training"]
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=train_cfg["num_train_epochs"],
    per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
    per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
    gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
    learning_rate=train_cfg["learning_rate"],
    lr_scheduler_type=train_cfg["lr_scheduler_type"],
    warmup_ratio=train_cfg["warmup_ratio"],
    optim=train_cfg["optim"],
    weight_decay=train_cfg["weight_decay"],
    max_grad_norm=train_cfg["max_grad_norm"],
    logging_steps=train_cfg["logging_steps"],
    eval_strategy=train_cfg["eval_strategy"],
    eval_steps=train_cfg["eval_steps"],
    save_strategy=train_cfg["save_strategy"],
    save_steps=train_cfg["save_steps"],
    save_total_limit=train_cfg["save_total_limit"],
    remove_unused_columns=False,
    load_best_model_at_end=train_cfg["load_best_model_at_end"],
    metric_for_best_model=train_cfg["metric_for_best_model"],
    greater_is_better=train_cfg["greater_is_better"],
    bf16=use_bf16,
    fp16=not use_bf16,
    group_by_length=train_cfg["group_by_length"],
    dataloader_num_workers=train_cfg["dataloader_num_workers"],
    report_to=train_cfg["report_to"],
    disable_tqdm=train_cfg["disable_tqdm"]
)

effective_batch_size = (
    training_args.per_device_train_batch_size
    * training_args.gradient_accumulation_steps
)
steps_per_epoch = len(train_dataset) // effective_batch_size
total_steps = int(steps_per_epoch * training_args.num_train_epochs)

print("✓ Training arguments configured")
print(f"  - Training samples: {len(train_dataset):,}")
print(f"  - Epochs: {training_args.num_train_epochs}")
print(f"  - Batch size: {training_args.per_device_train_batch_size}")
print(f"  - Gradient accumulation: {training_args.gradient_accumulation_steps}")
print(f"  - Effective batch size: {effective_batch_size}")
print(f"  - Learning rate: {training_args.learning_rate}")
print(f"  - Weight decay: {training_args.weight_decay}")
print(f"  - Gradient clipping: {training_args.max_grad_norm}")
print(f"  - Steps per epoch: {steps_per_epoch:,}")
print(f"  - Total steps: {total_steps:,}")
print(f"  - Estimated time: ~{(total_steps * 5.5 / 3600):.1f} hours")
print(f"  - Log every: {training_args.logging_steps} steps")
print(f"  - Eval/save every: {training_args.eval_steps} steps")
print(f"  - Precision: {'BF16' if use_bf16 else 'FP16'}")
print()

print("Initializing SFTTrainer...")
trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    peft_config=peft_config,
    processing_class=tokenizer,
    args=training_args
)
print("✓ SFTTrainer initialized")
print()

print("=" * 80)
print("STARTING TRAINING")
print("=" * 80)
print()

trainer.train()

print()
print("=" * 80)
print("TRAINING COMPLETED")
print("=" * 80)
print()

print(f"Saving final adapter to {FINAL_ADAPTER_DIR}...")
trainer.save_model(FINAL_ADAPTER_DIR)
tokenizer.save_pretrained(FINAL_ADAPTER_DIR)
print(f"✓ Final adapter saved to {FINAL_ADAPTER_DIR}")
print()

print("=" * 80)
print("EVALUATING ON TEST SET")
print("=" * 80)
print()

print(f"Test samples: {len(test_dataset):,}")
test_results = trainer.evaluate(eval_dataset=test_dataset)

print("\nTest Results:")
print("-" * 40)
for key, value in test_results.items():
    print(f"  {key}: {value:.4f}")
print()

print("=" * 80)
print("ALL DONE!")
print("=" * 80)
print(f"✓ Final adapter: {FINAL_ADAPTER_DIR}")
print(f"✓ Training logs: {OUTPUT_DIR}")
print(f"✓ Best checkpoint loaded based on validation loss")
print(f"✓ Training samples: {len(train_dataset):,} (random 50K)")
print(f"✓ Validation samples: {len(eval_dataset):,}")
print(f"✓ Test samples: {len(test_dataset):,}")
print()
print("Inference example:")
print("-" * 40)
print("""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    device_map="auto",
    torch_dtype=torch.bfloat16
)
model = PeftModel.from_pretrained(base_model, "./final_adapter")
tokenizer = AutoTokenizer.from_pretrained("./final_adapter")

focal_method = \"\"\"public int add(int a, int b) { return a + b; }\"\"\"

messages = [
    {"role": "system", "content": "You are a precise Java unit-test generator using JUnit 5."},
    {"role": "user", "content": f"Generate a complete JUnit test method for:\\n{focal_method}"}
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
""")
print("=" * 80)
