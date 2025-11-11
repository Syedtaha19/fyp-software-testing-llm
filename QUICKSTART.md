# Software Testing using LLM - Quick Start

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10.19-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)
![Time](https://img.shields.io/badge/Setup%20Time-~15%20mins-green.svg)

**Fast-track setup for experienced users**

[Full Guide](SETUP_GUIDE.md) • [Troubleshooting](SETUP_GUIDE.md#troubleshooting) • [FAQ](SETUP_GUIDE.md#faq)

</div>

---

## 1. Vast.ai Setup (5 minutes)
```bash
# 1. Create account: https://vast.ai
# 2. Add $20 credits
# 3. Generate SSH key:
ssh-keygen -t ed25519
# 4. Add key to Vast.ai: Account → SSH Keys
```

## 2. Create Instance (2 minutes)
```bash
# Filters: RTX 3060, 24GB VRAM, 80GB storage
# Image: pytorch/pytorch:24.10-py3
# Click RENT → Start instance
# Copy SSH command
```

## 3. Connect & Setup (10 minutes)
```bash
# Connect
ssh -p [PORT] root@[IP] -L 8080:localhost:8080

# Setup environment
apt-get update && apt-get install -y python3.10 python3.10-venv git
cd /workspace && mkdir finetuning && cd finetuning
python3.10 -m venv venv && source venv/bin/activate

# Clone repo (or upload files)
git clone <YOUR_REPO> .

# Install dependencies
pip install -r requirements.txt

# Login to HuggingFace
huggingface-cli login
```

## 4. Prepare Dataset (2 hours)
```bash
# Download Methods2Test
wget https://github.com/microsoft/methods2test/raw/main/corpus/raw/fm_fc/train.tar.bz2
tar -xjf train.tar.bz2

# Run curation
python curate_dataset.py \
  --input_methods input.methods.txt \
  --output_tests output.tests.txt \
  --out_dir /workspace/finetuning/dataset \
  --train_frac 0.85 --val_frac 0.05
```

## 5. Train Model (8-12 hours)
```bash
# Start training
nohup python train_model.py > training.log 2>&1 &

# Monitor progress
tail -f training.log

# In another terminal, watch GPU
watch -n 1 nvidia-smi
```

## 6. Evaluate (1 hour)
```bash
python evaluate_model.py
cat evaluation_results.txt
```

## 7. Download Results
```powershell
# From local machine
scp -P [PORT] -r root@[IP]:/workspace/finetuning/final_adapter ./
scp -P [PORT] root@[IP]:/workspace/finetuning/evaluation_*.* ./
```

## 8. Cleanup
```bash
# DESTROY INSTANCE on Vast.ai web interface to stop billing!
```

## Expected Results

| Metric | Target | Time | Cost |
|--------|--------|------|------|
| F1-Score | > 60% | ~10 hrs | $3-5 |
| BLEU | > 50% | | |
| Model Size | ~200MB | | |

## Quick Fixes

<details>
<summary><b>Common Issues</b></summary>

```bash
# Out of memory → Reduce batch size in config.py
"per_device_train_batch_size": 1

# Slow training → Check GPU usage
nvidia-smi

# Package error → Upgrade pip
pip install --upgrade pip setuptools wheel

# Disk full → Remove archive
rm train.tar.bz2
```

</details>

## File Structure After Setup

```
/workspace/finetuning/
├── config.py                    # Configuration
├── train_model.py               # Training script
├── evaluate_model.py            # Evaluation script
├── curate_dataset.py            # Dataset curation
├── requirements.txt             # Dependencies
│
├── input.methods.txt            # Raw input data
├── output.tests.txt             # Raw output data
│
├── dataset/                     # Processed dataset
│   ├── train/
│   ├── validation/
│   └── test/
│
├── results/                     # Training checkpoints
│   ├── checkpoint-500/
│   ├── checkpoint-1000/
│   └── ...
│
├── final_adapter/               # Fine-tuned adapter
└── evaluation_results.txt      # Metrics & results
```

---

<div align="center">

**Need detailed instructions?**

See [SETUP_GUIDE.md](SETUP_GUIDE.md) for complete step-by-step guide

[Troubleshooting](SETUP_GUIDE.md#troubleshooting) • [FAQ](SETUP_GUIDE.md#faq) • [Cost Guide](SETUP_GUIDE.md#cost-estimation)

</div>
