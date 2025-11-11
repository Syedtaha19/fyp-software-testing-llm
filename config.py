"""Configuration for fine-tuning Llama-3 with QLoRA."""

paths_config = {
    "model_name": "meta-llama/Llama-3.2-3B-Instruct",
    "data_dir": "/workspace/finetuning/dataset",
    "output_dir": "/workspace/finetuning/results",
    "final_adapter_dir": "/workspace/finetuning/final_adapter",
}

dataset_config = {
    "target_train_size": 50000,
    "val_target_size": 5000,
    "random_seed": 42,
}

training_config = {
    "num_train_epochs": 2.0,
    "per_device_train_batch_size": 2,
    "per_device_eval_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "learning_rate": 1e-4,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.03,
    "optim": "paged_adamw_8bit",
    "weight_decay": 0.01,
    "max_grad_norm": 0.3,
    "logging_steps": 50,
    "eval_strategy": "steps",
    "eval_steps": 500,
    "save_strategy": "steps",
    "save_steps": 500,
    "save_total_limit": 3,
    "load_best_model_at_end": True,
    "metric_for_best_model": "eval_loss",
    "greater_is_better": False,
    "group_by_length": True,
    "dataloader_num_workers": 4,
    "report_to": "none",
    "disable_tqdm": False,
}

lora_config = {
    "r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.1,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
}

quantization_config = {
    "load_in_4bit": True,
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_quant_type": "nf4",
}

def get_config():
    """Returns unified configuration dictionary."""
    return {
        "paths": paths_config,
        "dataset": dataset_config,
        "training": training_config,
        "lora": lora_config,
        "quantization": quantization_config,
    }
