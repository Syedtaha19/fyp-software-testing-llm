# Software Testing using Large Language Model using Llama 3.2-3B-Instruct

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10.19-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)
![GPU](https://img.shields.io/badge/GPU-RTX%203090%2024GB-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**Automated Java unit test generation using fine-tuned Llama-3.2-3B-Instruct with QLoRA**

[Setup Guide](SETUP_GUIDE.md) • [Quick Start](QUICKSTART.md) • [Results](#results) • [Usage](#usage)

</div>

---

## About This Project

This repository contains a complete pipeline for fine-tuning **Meta's Llama-3.2-3B-Instruct** model to automatically generate JUnit test cases from Java focal methods. The project uses **QLoRA (Quantized Low-Rank Adaptation)** for parameter-efficient fine-tuning, making it possible to train on consumer GPUs with minimal cost.

### What This Does

Given a Java method as input, the fine-tuned model generates corresponding JUnit test cases with:
- Proper test annotations (`@Test`)
- Meaningful assertions
- Edge case coverage
- Clean, readable test code

**Example:**
```java
// Input: Focal Method
public int add(int a, int b) {
    return a + b;
}

// Output: Generated Test Case
@Test
public void testAdd_PositiveNumbers_ReturnsCorrectSum() {
    Calculator calc = new Calculator();
    assertEquals(5, calc.add(2, 3));
}
```

### Why This Matters

- **Saves Development Time**: Automates tedious test writing
- **Improves Code Coverage**: Generates comprehensive test cases
- **Maintains Quality**: Produces readable, standard-compliant tests
- **Accessible Training**: Costs only ~$5 USD (final training run) to train on cloud GPUs

---

## Training Details

### Dataset

**Microsoft Methods2Test Corpus** ([GitHub Repository](https://github.com/microsoft/methods2test))
- Download: [train.tar.bz2](https://github.com/microsoft/methods2test/raw/main/corpus/raw/fm_fc/train.tar.bz2)

**Dataset Curation:**

| Category | Count | Percentage |
|----------|-------|------------|
| Total method-test pairs (input) | 624,022 | 100% |
| Rejected - No @Test annotation | 3 | <0.01% |
| Rejected - No assertions | 142,532 | 22.8% |
| Rejected - Token limit exceeded | 554 | 0.09% |
| Rejected - Duplicates | 8,249 | 1.3% |
| **Final** | **472,684** | **75.7% retention** |

- 50,000 samples used for training (random subset)
- Split: 85% train / 5% validation / 10% test

### Model Architecture

**Base Model:** Llama-3.2-3B-Instruct (Meta AI)
- 3 billion parameters
- Instruction-tuned for following prompts
- Optimized for code understanding

**Fine-tuning Method:** QLoRA (Quantized Low-Rank Adaptation)
- 4-bit quantization (reduces memory by 75%)
- LoRA rank: 32, alpha: 64
- Trainable parameters: ~40M (1.3% of total)
- Target modules: Query, Key, Value, Output projections

### Training Configuration

| Parameter | Value | Reasoning |
|-----------|-------|-----------|
| **Batch Size** | 2 (effective: 16) | Maximizes GPU utilization |
| **Learning Rate** | 1e-4 | Stable convergence for LoRA |
| **Epochs** | 2.0 | Prevents overfitting |
| **Optimizer** | Paged AdamW 8-bit | Memory-efficient |
| **Scheduler** | Cosine with 3% warmup | Smooth learning rate decay |

**Hardware Used:** NVIDIA RTX 3090 24GB
**Training Time:** ~10 hours
**Total Cost:** ~$5 USD on Vast.ai (final training run)

Total project cost across all pilot experiments and the final run was approximately $110 USD.

---

## Results

### Performance Metrics

Evaluated on 100 held-out test samples:

| Metric | Score | Interpretation |
|--------|-------|----------------|
| **Precision** | 58.69% | Generated tests show moderate relevance |
| **Recall** | 48.31% | Captures significant portion of test scenarios |
| **F1-Score** | 51.23% | Balanced performance |
| **BLEU** | 11.73% | Moderate similarity to reference tests |

### What These Numbers Mean

- **F1 > 51%**: Model generates useful test cases with room for improvement
- **Precision ~59%**: Most generated tests are relevant to the focal method
- **Recall ~48%**: Model captures nearly half of expected test scenarios
- **BLEU ~12%**: Generated tests differ structurally from reference but maintain semantic correctness

---

## Repository Structure

```
├── config.py               # Training hyperparameters
├── train_model.py          # Fine-tuning script
├── evaluate_model.py       # Evaluation & metrics
├── curate_dataset.py       # Dataset preprocessing
├── requirements.txt        # Python dependencies
│
├── SETUP_GUIDE.md         # Detailed setup (600+ lines)
├── QUICKSTART.md          # Quick reference
└── README.md              # This file
```

---

## Getting Started

### Prerequisites

- **GPU**: NVIDIA RTX 3090 24GB (16GB+ VRAM minimum; 24GB recommended for training)
- **Storage**: 80GB free space
- **Budget**: ~$5-10 USD for cloud GPU rental

### Installation & Training

**Full guide:** [SETUP_GUIDE.md](SETUP_GUIDE.md) (comprehensive, beginner-friendly)
**Quick start:** [QUICKSTART.md](QUICKSTART.md) (for experienced users)

**Estimated time:** ~15 hours total (approximately 2 hours dataset preparation, ~10 hours training, ~1 hour evaluation, plus setup overhead)

---

## Usage

### Using the Fine-tuned Model

```python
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

focal_method = """public int add(int a, int b) { return a + b; }"""

messages = [
    {"role": "system", "content": "You are a precise Java unit-test generator using JUnit 5."},
    {"role": "user", "content": f"""Generate a complete JUnit test method for the focal method below.

Requirements:
- Use @Test annotation
- Test method name should describe what is being tested
- Include necessary setup and initialization
- Use appropriate JUnit assertions

Focal Method:
{focal_method}"""}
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
```

### Training Your Own Model

**Step-by-step guide:** [SETUP_GUIDE.md](SETUP_GUIDE.md) - Complete tutorial for beginners
**Quick reference:** [QUICKSTART.md](QUICKSTART.md) - For experienced users

**Basic workflow:**
```bash
# 1. Prepare dataset (2 hours)
python curate_dataset.py --input_methods input.methods.txt \
  --output_tests output.tests.txt --out_dir ./dataset

# 2. Train model (10 hours)
python train_model.py

# 3. Evaluate results (1 hour)
python evaluate_model.py
```

---

## Technical Stack

| Component | Technology |
|-----------|------------|
| **Base Model** | Llama-3.2-3B-Instruct (Meta AI) |
| **Fine-tuning** | QLoRA with 4-bit quantization |
| **Framework** | PyTorch 2.0+, Hugging Face Transformers |
| **Libraries** | PEFT, TRL, bitsandbytes |
| **Dataset** | Microsoft Methods2Test (624K raw → 472K curated) |
| **Hardware** | NVIDIA RTX 3090 24GB |
| **Platform** | Vast.ai cloud GPU rental |

---

## Key Files

- **[config.py](config.py)** - All training hyperparameters in one place
- **[train_model.py](train_model.py)** - Main training loop with QLoRA
- **[evaluate_model.py](evaluate_model.py)** - Metrics calculation (Precision, Recall, F1, BLEU)
- **[curate_dataset.py](curate_dataset.py)** - Dataset filtering and preprocessing
- **[requirements.txt](requirements.txt)** - Python dependencies (13 packages)

---

## Project Origins

This is a **Final Year Project (FYP)** demonstrating practical application of large language models for software engineering. The project showcases:

- **Parameter-efficient fine-tuning** on limited hardware
- **Cost-effective ML deployment** using cloud GPU rentals
- **Measurable results** with proper evaluation metrics
- **Reproducible research** with detailed documentation

## Acknowledgments

- **Meta AI** - Llama-3.2 base model
- **Microsoft Research** - Methods2Test dataset
- **Hugging Face** - Transformers ecosystem
- **Tim Dettmers** - QLoRA and bitsandbytes libraries
- **Vast.ai** - Affordable GPU compute

## License

MIT License - See LICENSE file for details

## Documentation

- [SETUP_GUIDE.md](SETUP_GUIDE.md) - Complete setup tutorial (600+ lines)
- [QUICKSTART.md](QUICKSTART.md) - Quick reference for experienced users
- [FAQ](SETUP_GUIDE.md#faq) - Frequently asked questions
- [Troubleshooting](SETUP_GUIDE.md#troubleshooting) - Common issues and solutions

---

<div align="center">

**Built for educational and research purposes**

Questions? Check the [FAQ](SETUP_GUIDE.md#faq) or [Setup Guide](SETUP_GUIDE.md)

</div>
