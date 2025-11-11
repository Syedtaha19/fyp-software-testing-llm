#!/usr/bin/env python3
"""Model evaluation script with proper output extraction."""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from datasets import load_from_disk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import re
import json
from tqdm import tqdm

print("=" * 80)
print("MODEL EVALUATION - Checkpoint 6000")
print("=" * 80)

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print("Loading base model...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16
)

print("Loading LoRA adapter from checkpoint-6000...")
model = PeftModel.from_pretrained(base_model, "/workspace/finetuning/results/checkpoint-6000")
model.eval()

print("Loading test dataset...")
dataset = load_from_disk("/workspace/finetuning/dataset")
test_data = dataset['test']

print(f"\nTotal test samples: {len(test_data)}")
print("Evaluating on 100 samples...")
num_eval_samples = min(100, len(test_data))
test_samples = test_data.select(range(num_eval_samples))

def tokenize_code(code):
    """Tokenize code into tokens for comparison."""
    code = re.sub(r'\s+', ' ', code.strip())
    tokens = re.findall(r'\w+|[^\w\s]', code)
    return [t.strip() for t in tokens if t.strip()]

def calculate_metrics(generated, expected):
    """Calculate Precision, Recall, F1-Score."""
    gen_tokens = set(tokenize_code(generated))
    exp_tokens = set(tokenize_code(expected))

    if not gen_tokens:
        return 0.0, 0.0, 0.0

    true_positives = len(gen_tokens & exp_tokens)
    precision = true_positives / len(gen_tokens) if gen_tokens else 0.0
    recall = true_positives / len(exp_tokens) if exp_tokens else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1

def calculate_bleu(generated, expected):
    """Calculate BLEU score."""
    gen_tokens = tokenize_code(generated)
    exp_tokens = tokenize_code(expected)

    if not gen_tokens or not exp_tokens:
        return 0.0

    smoothing = SmoothingFunction().method1
    return sentence_bleu([exp_tokens], gen_tokens, smoothing_function=smoothing)

def extract_assistant_response(full_output, prompt_length):
    """Extract assistant response from generated output."""
    if "<|start_header_id|>assistant<|end_header_id|>" in full_output:
        parts = full_output.split("<|start_header_id|>assistant<|end_header_id|>")
        assistant_response = parts[-1]
        if "<|eot_id|>" in assistant_response:
            assistant_response = assistant_response.split("<|eot_id|>")[0]
        return assistant_response.strip()

    prompt_decoded = tokenizer.decode(tokenizer.encode(full_output[:prompt_length]), skip_special_tokens=False)
    if prompt_decoded in full_output:
        return full_output[len(prompt_decoded):].strip()

    return full_output.strip()

print("\nStarting evaluation...")
total_precision = 0.0
total_recall = 0.0
total_f1 = 0.0
total_bleu = 0.0
sample_outputs = []

for i, example in enumerate(tqdm(test_samples, desc="Evaluating")):
    focal_method = example['input']
    expected_output = example['output']

    messages = [
        {"role": "system", "content": "You are a precise Java unit-test generator using JUnit 5."},
        {"role": "user", "content": f"""Generate a complete JUnit test class with multiple test methods for the focal method below.

Requirements:
- Generate AT LEAST 3 test methods (normal case, edge case, exception case)
- Each test method should have AT LEAST 2 assertions
- Use @Test annotation
- Test method name should describe what is being tested
- Include necessary setup/initialization

Focal Method:
{focal_method}

Generate the complete test class:"""}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=3072)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=700,
            temperature=1.0,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_text_with_special = tokenizer.decode(outputs[0], skip_special_tokens=False)
    generated_output = extract_assistant_response(generated_text_with_special, len(prompt))
    generated_output = generated_output.replace("<|eot_id|>", "")
    generated_output = generated_output.replace("<|end_header_id|>", "")
    generated_output = generated_output.replace("<|start_header_id|>", "")
    generated_output = generated_output.strip()

    precision, recall, f1 = calculate_metrics(generated_output, expected_output)
    bleu = calculate_bleu(generated_output, expected_output)

    total_precision += precision
    total_recall += recall
    total_f1 += f1
    total_bleu += bleu

    if i < 10:
        sample_outputs.append({
            'sample_id': i + 1,
            'focal_method': focal_method[:500],
            'expected': expected_output[:500],
            'generated': generated_output[:500],
            'metrics': {
                'precision': f"{precision*100:.2f}%",
                'recall': f"{recall*100:.2f}%",
                'f1': f"{f1*100:.2f}%",
                'bleu': f"{bleu*100:.2f}%"
            }
        })

avg_precision = (total_precision / num_eval_samples) * 100
avg_recall = (total_recall / num_eval_samples) * 100
avg_f1 = (total_f1 / num_eval_samples) * 100
avg_bleu = (total_bleu / num_eval_samples) * 100

print("\n" + "=" * 80)
print("MODEL EVALUATION RESULTS - Checkpoint 6000")
print("=" * 80)
print(f"\nEvaluated on {num_eval_samples} test samples")
print(f"\nAverage Precision: {avg_precision:.2f}%")
print(f"Average Recall:    {avg_recall:.2f}%")
print(f"Average F1-Score:  {avg_f1:.2f}%")
print(f"Average BLEU:      {avg_bleu:.2f}%")

print("\n" + "=" * 80)
print("TARGET COMPARISON (50% threshold)")
print("=" * 80)
print(f"Precision:  {avg_precision:.2f}% {'TARGET MET' if avg_precision >= 50 else 'Below target'}")
print(f"Recall:     {avg_recall:.2f}% {'TARGET MET' if avg_recall >= 50 else 'Below target'}")
print(f"F1-Score:   {avg_f1:.2f}% {'TARGET MET' if avg_f1 >= 50 else 'Below target'}")
print(f"BLEU:       {avg_bleu:.2f}% {'TARGET MET' if avg_bleu >= 50 else 'Below target'}")

with open("evaluation_results.txt", 'w') as f:
    f.write("MODEL EVALUATION RESULTS - Checkpoint 6000\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Samples: {num_eval_samples}\n")
    f.write(f"Precision: {avg_precision:.2f}%\n")
    f.write(f"Recall:    {avg_recall:.2f}%\n")
    f.write(f"F1-Score:  {avg_f1:.2f}%\n")
    f.write(f"BLEU:      {avg_bleu:.2f}%\n")

with open("evaluation_samples.json", 'w') as f:
    json.dump(sample_outputs, f, indent=2)

print(f"\nResults saved to: evaluation_results.txt")
print(f"Samples saved to: evaluation_samples.json")

print("\n" + "=" * 80)
print("SAMPLE OUTPUTS (First 2)")
print("=" * 80)

for sample in sample_outputs[:2]:
    print(f"\n--- SAMPLE {sample['sample_id']} ---")
    print(f"\nFocal Method:\n{sample['focal_method']}")
    print(f"\nExpected:\n{sample['expected']}")
    print(f"\nGenerated:\n{sample['generated']}")
    print(f"\nMetrics: P={sample['metrics']['precision']}, R={sample['metrics']['recall']}, F1={sample['metrics']['f1']}, BLEU={sample['metrics']['bleu']}")
    print("-" * 80)

print("\n" + "=" * 80)
print("EVALUATION COMPLETE!")
print("=" * 80)
