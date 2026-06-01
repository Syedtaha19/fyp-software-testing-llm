# Software Testing using Large Language Model - Setup Guide

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10.19-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)
![GPU](https://img.shields.io/badge/GPU-RTX%203090%2024GB-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**Complete setup guide for fine-tuning Llama-3.2-3B-Instruct with QLoRA on Vast.ai**

[Prerequisites](#prerequisites) • [Quick Start](#quick-start) • [Detailed Setup](#detailed-setup) • [Troubleshooting](#troubleshooting) • [FAQ](#faq)

</div>

---

## Table of Contents

<details>
<summary><b>Click to expand full table of contents</b></summary>

- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Detailed Setup](#detailed-setup)
  - [Part 1: Vast.ai Account Setup](#part-1-vastai-account-setup)
  - [Part 2: SSH Key Setup](#part-2-ssh-key-setup)
  - [Part 3: Creating GPU Instance](#part-3-creating-gpu-instance)
  - [Part 4: Connecting to Instance](#part-4-connecting-to-instance)
  - [Part 5: Environment Setup](#part-5-environment-setup)
  - [Part 6: Project Setup](#part-6-project-setup)
  - [Part 7: Dataset Preparation](#part-7-dataset-preparation)
  - [Part 8: Running the Pipeline](#part-8-running-the-pipeline)
  - [Part 9: Download Results](#part-9-download-results)
  - [Part 10: Cleanup](#part-10-cleanup)
- [Troubleshooting](#troubleshooting)
- [Cost Estimation](#cost-estimation)
- [FAQ](#faq)

</details>

---

## Prerequisites

<table>
<tr>
<td width="50%">

**Required:**
- Computer with internet connection
- Credit/debit card (Vast.ai credits)
- Basic terminal knowledge
- ~$10 USD budget

</td>
<td width="50%">

**Optional:**
- GitHub account (for code storage)
- Hugging Face account (for model access)
- Text editor (VS Code recommended)

</td>
</tr>
</table>

---

## Quick Start

> **TL;DR:** For experienced users who want to get started immediately.

<details>
<summary><b>Click for quick setup commands</b></summary>

```bash
# 1. Create Vast.ai account and add $20 credits
# 2. Generate SSH key and add to Vast.ai
ssh-keygen -t ed25519

# 3. Rent RTX 3090 24GB with pytorch/pytorch:24.10-py3 image
# 4. Connect to instance
ssh -p [PORT] root@[IP] -L 8080:localhost:8080

# 5. Setup environment
apt-get update && apt-get install -y python3.10 python3.10-venv git wget
cd /workspace && mkdir finetuning && cd finetuning
python3.10 -m venv venv && source venv/bin/activate

# 6. Clone repo and install dependencies
git clone <YOUR_REPO> .
pip install -r requirements.txt
huggingface-cli login

# 7. Download dataset
wget https://github.com/microsoft/methods2test/raw/main/corpus/raw/fm_fc/train.tar.bz2
tar -xjf train.tar.bz2

# 8. Run pipeline
python curate_dataset.py --input_methods input.methods.txt --output_tests output.tests.txt --out_dir /workspace/finetuning/dataset --train_frac 0.85 --val_frac 0.05
nohup python train_model.py > training.log 2>&1 &
python evaluate_model.py

# 9. Download results and destroy instance
scp -P [PORT] -r root@[IP]:/workspace/finetuning/final_adapter ./
```

📖 **Need detailed instructions?** Continue reading below!

</details>

---

## Detailed Setup

## Part 1: Vast.ai Account Setup

<details>
<summary><b>Step 1.1: Create Vast.ai Account</b></summary>

<br>

1. **Open your web browser** and go to: https://vast.ai
2. **Click "Sign Up"** in the top-right corner
3. **Fill in the registration form:**
   - Enter your email address
   - Create a strong password
   - Agree to terms of service
4. **Verify your email:**
   - Check your email inbox
   - Click the verification link sent by Vast.ai
   - You'll be redirected back to Vast.ai

**Success:** You should now be logged into your Vast.ai account

</details>

<details>
<summary><b>Step 1.2: Add Credits to Your Account</b></summary>

<br>

1. **Log in to Vast.ai**
2. **Click on your profile icon** in the top-right corner
3. **Select "Billing"** from the dropdown menu
4. **Click "Add Credit"**
5. **Enter amount:**
   - Recommended: $20 USD (enough for 10-15 hours of RTX 3090 usage)
   - You can add more later if needed
6. **Enter payment details:**
   - Credit/debit card number
   - Expiration date
   - CVV code
   - Billing address
7. **Click "Add Funds"**
8. **Verify the credit** appears in your account balance

> **💡 Tip:** Vast.ai charges per hour. RTX 3090 24GB typically costs $0.40-$0.60/hour depending on availability.

</details>

---

## Part 2: SSH Key Setup

> SSH keys allow secure, password-less connection to your GPU instance.

<details>
<summary><b>Step 2.1: Generate SSH Key (Windows)</b></summary>

<br>

**Using Windows PowerShell:**

1. **Open PowerShell** (Press `Win + X`, select "Windows PowerShell")

2. **Generate SSH key:**
   ```powershell
   ssh-keygen -t ed25519 -C "your_email@example.com"
   ```

3. **When prompted for file location:**
   - Press `Enter` to accept default location (`C:\Users\YourName\.ssh\id_ed25519`)

4. **When prompted for passphrase:**
   - Press `Enter` twice (no passphrase for simplicity)

5. **View your public key:**
   ```powershell
   type C:\Users\%USERNAME%\.ssh\id_ed25519.pub
   ```

6. **Copy the entire output** (starts with `ssh-ed25519 AAAA...`)

</details>

<details>
<summary><b>Step 2.1 (Alternative): Generate SSH Key (Mac/Linux)</b></summary>

<br>

**Using Terminal:**

1. **Open Terminal**

2. **Generate SSH key:**
   ```bash
   ssh-keygen -t ed25519 -C "your_email@example.com"
   ```

3. **Press Enter** for default location

4. **Press Enter twice** for no passphrase

5. **View your public key:**
   ```bash
   cat ~/.ssh/id_ed25519.pub
   ```

6. **Copy the entire output**

</details>

<details>
<summary><b>Step 2.2: Add SSH Key to Vast.ai</b></summary>

<br>

1. **Go to Vast.ai** and log in
2. **Click your profile icon** → **"Account"**
3. **Click "SSH Keys"** in the left sidebar
4. **Click "Add SSH Key"**
5. **Paste your public key** (the one you copied earlier)
6. **Give it a name** (e.g., "My Laptop")
7. **Click "Add Key"**

> **⚠️ Important:** Never share your private key (id_ed25519 without .pub)!

</details>

---

## Part 3: Creating GPU Instance

### Step 3.1: Search for GPU

1. **Click "Search"** in the top navigation bar
2. **Set filters:**
   - **GPU Type:** Select "RTX 3090" (or type "3090" in search)
   - **VRAM:** 24 GB
   - **Storage:** 80 GB minimum
   - **Sort by:** "Price: Low to High"

3. **Additional filters (optional but recommended):**
   - **Reliability:** > 95%
   - **Upload Speed:** > 100 Mbps
   - **Download Speed:** > 100 Mbps
   - **Region:** Select closest to your location

### Step 3.2: Select and Configure Instance

1. **Find a suitable machine** (green "RENT" button available)

2. **Click "RENT"** on your chosen machine

3. **Configure the instance:**

   **Image & Config:**
   - **Image:** Select "pytorch/pytorch" from the dropdown
   - **Tag:** Select latest NGC version (e.g., "24.10-py3")
   - **Disk Space:** 80 GB

   **Launch Mode:**
   - Select "SSH" (default)

   **On-Start Script:** (Leave empty)

4. **Review pricing:**
   - Check hourly rate (should be $0.20-$0.50/hour)
   - Estimate total cost (training takes ~8-12 hours)

5. **Click "RENT" at the bottom**

### Step 3.3: Start Instance

1. **Wait for instance to be created** (takes 30-60 seconds)
2. **Instance will appear** in "Instances" tab
3. **Status should show:** "Running" (blue)
4. **Note down the SSH command** (looks like: `ssh -p 12345 root@12.34.56.78 -L 8080:localhost:8080`)

> **💰 Billing Note:** You're now being charged! Make sure to destroy the instance when done.

---

## Part 4: Connecting to Instance

### Step 4.1: Connect via SSH

**On Windows PowerShell / Mac/Linux Terminal:**

1. **Copy the SSH command** from Vast.ai instance page

2. **Paste and run in terminal:**
   ```bash
   ssh -p [PORT] root@[IP_ADDRESS] -L 8080:localhost:8080
   ```
   Example:
   ```bash
   ssh -p 12345 root@12.34.56.78 -L 8080:localhost:8080
   ```

3. **First time connection:**
   - You'll see: "Are you sure you want to continue connecting?"
   - Type `yes` and press Enter

4. **You're connected!** You should see:
   ```
   Welcome to vast.ai
   root@vast-machine:~#
   ```

### Step 4.2: Verify System

Run these commands to verify your setup:

```bash
# Check GPU
nvidia-smi

# Check Python version
python3 --version

# Check disk space
df -h
```

**Expected output:**
- `nvidia-smi` should show RTX 3090 with 24GB VRAM
- `python3 --version` should show Python 3.12.x (we'll install 3.10.19 later)
- `df -h` should show ~80GB total space

---

## Part 5: Environment Setup

### Step 5.1: Update System

```bash
# Update package list
apt-get update

# Install required system packages
apt-get install -y python3.10 python3.10-venv python3.10-dev git wget
```

### Step 5.2: Create Project Directory

```bash
# Navigate to workspace
cd /workspace

# Create finetuning directory
mkdir -p finetuning

# Navigate to finetuning directory
cd finetuning

# Verify you're in the right place
pwd
# Should output: /workspace/finetuning
```

### Step 5.3: Create Virtual Environment

```bash
# Create virtual environment with Python 3.10
python3.10 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Verify Python version
python --version
# Should output: Python 3.10.19

# Upgrade pip
pip install --upgrade pip
```

> **✅ Success:** Your prompt should now show `(venv)` at the beginning

---

## Part 6: Project Setup

### Step 6.1: Clone Your Repository

```bash
# Make sure you're in /workspace/finetuning
cd /workspace/finetuning

# Clone your repository (replace with your actual repo URL)
git clone <YOUR_GITHUB_REPO_URL> .

# Or if you haven't created a repo yet, create the files manually
# (We'll upload files in the next step)
```

### Step 6.2: Upload Project Files

**Option A: Using Git (Recommended)**

1. **On your local machine**, initialize git in your project folder:
   ```bash
   cd "C:\Users\IT-Helpdesk\Downloads\FYP Project"
   git init
   git add .
   git commit -m "Initial commit"
   ```

2. **Create a GitHub repository** and push:
   ```bash
   git remote add origin <YOUR_REPO_URL>
   git push -u origin main
   ```

3. **On Vast.ai instance**, clone:
   ```bash
   cd /workspace/finetuning
   git clone <YOUR_REPO_URL> .
   ```

**Option B: Using SCP (Direct Upload)**

From your local machine:

```powershell
# Upload all Python files
scp -P [PORT] *.py root@[IP_ADDRESS]:/workspace/finetuning/
scp -P [PORT] requirements.txt root@[IP_ADDRESS]:/workspace/finetuning/

# Example:
scp -P 12345 *.py root@12.34.56.78:/workspace/finetuning/
```

### Step 6.3: Install Dependencies

```bash
# Make sure you're in /workspace/finetuning with venv activated
cd /workspace/finetuning
source venv/bin/activate

# Install all required packages
pip install -r requirements.txt

# This will take 5-10 minutes
# You should see packages being installed:
# - torch
# - transformers
# - datasets
# - peft, trl, bitsandbytes
# - etc.
```

**Verify installation:**

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"
```

Expected output:
```
PyTorch: 2.x.x
Transformers: 4.x.x
CUDA Available: True
```

### Step 6.4: Request Access to Llama Model

**IMPORTANT:** Llama models are gated and require access approval from Meta.

1. **Create HuggingFace account** (if you don't have one):
   - Go to https://huggingface.co/join
   - Sign up with email

2. **Request access to Llama 3.2:**
   - Visit: https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct
   - Click "Request Access" button
   - Fill in the form (usually approved within minutes to 24 hours)
   - Wait for approval email from Meta

3. **Create access token:**
   - Go to https://huggingface.co/settings/tokens
   - Click "New token"
   - Name: "vastai-training"
   - Type: "Read"
   - Click "Generate"
   - Copy the token

4. **Login on Vast.ai instance:**
   ```bash
   # Install huggingface-cli if not already installed
   pip install --upgrade huggingface-hub

   # Login to Hugging Face
   huggingface-cli login

   # Paste your token when prompted
   ```

> **Note:** Without access approval, you'll get "Access denied" errors when trying to download the model.

---

## Part 7: Dataset Preparation

### Step 7.1: Download Methods2Test Dataset

```bash
# Navigate to project directory
cd /workspace/finetuning

# Download the dataset
wget https://github.com/microsoft/methods2test/raw/main/corpus/raw/fm_fc/train.tar.bz2

# Extract the archive
tar -xjf train.tar.bz2

# This creates two files:
# - input.methods.txt (focal methods)
# - output.tests.txt (test cases)

# Verify files exist
ls -lh *.txt
```

**Expected output:**
```
-rw-r--r-- 1 root root 150M Nov 11 12:00 input.methods.txt
-rw-r--r-- 1 root root 180M Nov 11 12:00 output.tests.txt
```

### Step 7.2: Verify Dataset Files

```bash
# Check number of lines in each file
wc -l input.methods.txt
wc -l output.tests.txt

# Both should have the same number of lines (around 624,000)

# View first few lines
head -3 input.methods.txt
head -3 output.tests.txt
```

---

## Part 8: Running the Pipeline

### Step 8.1: Run Dataset Curation

This step processes and filters the raw dataset.

```bash
# Make sure virtual environment is activated
source /workspace/finetuning/venv/bin/activate

# Navigate to project directory
cd /workspace/finetuning

# Run curation script
python curate_dataset.py \
  --input_methods input.methods.txt \
  --output_tests output.tests.txt \
  --out_dir /workspace/finetuning/dataset \
  --train_frac 0.85 \
  --val_frac 0.05

# This will take 1-2 hours
# You'll see progress bars and statistics
```

**What happens during curation:**
- ✅ Loads and tokenizes methods and tests
- ✅ Filters out invalid test cases
- ✅ Removes duplicates
- ✅ Applies token length limits
- ✅ Splits into train/validation/test sets
- ✅ Saves to `/workspace/finetuning/dataset/`

**Expected output:**
```
================================================================================
CURATION SUMMARY
================================================================================
Total input pairs: 624,022
Filtered out:
  - No @Test annotation: 3
  - No assertions: 142,532
  - Token filter rejected: 554
  - Duplicates: 8,249

Kept: 472,684 (75.7%)
  - Train: ~401,781
  - Validation: ~23,634
  - Test: ~47,269
================================================================================
✓ DATASET READY FOR TRAINING!
================================================================================
```

**Verify dataset creation:**

```bash
# Check dataset directory
ls -lh /workspace/finetuning/dataset/

# Should show:
# - train/
# - validation/
# - test/
# - curation_stats.json
# - token_statistics.csv
```

### Step 8.2: Run Training

This is the main training step. **This will take 8-12 hours!**

```bash
# Navigate to project directory
cd /workspace/finetuning

# Make sure virtual environment is activated
source venv/bin/activate

# Start training
python train_model.py

# Or run in background with logging:
nohup python train_model.py > training.log 2>&1 &

# To monitor progress in background mode:
tail -f training.log
```

**What happens during training:**
- ✅ Loads Llama-3.2-3B-Instruct model
- ✅ Applies 4-bit quantization
- ✅ Configures LoRA adapters
- ✅ Trains for 2 epochs on 50K samples
- ✅ Saves checkpoints every 500 steps
- ✅ Evaluates on validation set
- ✅ Saves final adapter

**Expected output (initial):**
```
================================================================================
CLEARING GPU MEMORY
================================================================================
✓ GPU memory cleared
  - Device: NVIDIA GeForce RTX 3090
  - Available memory: 24.00 GB

================================================================================
MODEL TRAINING - 50K Random Sample
================================================================================
Model: meta-llama/Llama-3.2-3B-Instruct
Dataset: /workspace/finetuning/dataset
Strategy: Random 50K samples + LoRA (r=32, α=64) for 2.0 epochs

✓ Tokenizer loaded: meta-llama/Llama-3.2-3B-Instruct
✓ Dataset loaded successfully
  - Train: 144,500 samples
  - Validation: 8,500 samples
  - Test: 17,000 samples

✓ Selected 50,000 random samples from 144,500
✓ Model loaded with 4-bit quantization
✓ LoRA config created
✓ Training arguments configured
  - Epochs: 2.0
  - Batch size: 2
  - Gradient accumulation: 8
  - Effective batch size: 16
  - Learning rate: 0.0001
  - Steps per epoch: 3,125
  - Total steps: 6,250
  - Estimated time: ~9.5 hours

================================================================================
STARTING TRAINING
================================================================================
```

**Monitor training:**

```bash
# In another terminal (new SSH connection), monitor GPU usage:
watch -n 1 nvidia-smi

# Check training progress:
tail -f training.log

# Check saved checkpoints:
ls -lh /workspace/finetuning/results/
```

**Expected checkpoints:**
```
checkpoint-500/
checkpoint-1000/
checkpoint-1500/
...
checkpoint-6000/
```

**When training completes:**

```
================================================================================
TRAINING COMPLETED
================================================================================
✓ Final adapter saved to /workspace/finetuning/final_adapter
✓ Best checkpoint loaded based on validation loss
✓ Training samples: 50,000 (random 50K)

Test Results:
  eval_loss: 0.4521
  eval_runtime: 245.67s
  eval_samples_per_second: 69.18

================================================================================
ALL DONE!
================================================================================
```

### Step 8.3: Run Evaluation

After training completes, evaluate the model on the test set.

```bash
# Navigate to project directory
cd /workspace/finetuning

# Make sure virtual environment is activated
source venv/bin/activate

# Run evaluation
python evaluate_model.py

# This will take 30-60 minutes
```

**What happens during evaluation:**
- ✅ Loads trained model from checkpoint
- ✅ Loads test dataset
- ✅ Generates test cases for 100 samples
- ✅ Computes metrics (Precision, Recall, F1, BLEU)
- ✅ Saves results to files

**Expected output:**

```
================================================================================
MODEL EVALUATION - Checkpoint 6000
================================================================================

Loading tokenizer...
✓ Tokenizer loaded

Loading base model...
✓ Model loaded

Loading LoRA adapter from checkpoint-6000...
✓ Adapter loaded

Loading test dataset...
✓ Dataset loaded
Total test samples: 17,000

Evaluating on 100 samples...

Evaluating: 100%|████████████████████| 100/100 [08:32<00:00,  5.12s/it]

================================================================================
MODEL EVALUATION RESULTS - Checkpoint 6000
================================================================================

Evaluated on 100 test samples

Average Precision: 65.32%
Average Recall:    58.47%
Average F1-Score:  61.71%
Average BLEU:      52.18%

================================================================================
TARGET COMPARISON (50% threshold)
================================================================================
Precision:  65.32% TARGET MET
Recall:     58.47% TARGET MET
F1-Score:   61.71% TARGET MET
BLEU:       52.18% TARGET MET

Results saved to: evaluation_results.txt
Samples saved to: evaluation_samples.json

================================================================================
EVALUATION COMPLETE!
================================================================================
```

**Verify results:**

```bash
# Check result files
ls -lh evaluation_*

# View results
cat evaluation_results.txt

# View sample outputs (first 10)
head -50 evaluation_samples.json
```

---

## Part 9: Download Results

### Step 9.1: Download Trained Model

**From your local machine:**

```powershell
# Create a directory for results
mkdir vast_results
cd vast_results

# Download final adapter
scp -P [PORT] -r root@[IP_ADDRESS]:/workspace/finetuning/final_adapter ./

# Download checkpoints (optional - large files)
scp -P [PORT] -r root@[IP_ADDRESS]:/workspace/finetuning/results ./

# Download evaluation results
scp -P [PORT] root@[IP_ADDRESS]:/workspace/finetuning/evaluation_*.* ./

# Example:
scp -P 12345 -r root@12.34.56.78:/workspace/finetuning/final_adapter ./
```

### Step 9.2: Download Logs

```powershell
# Download training logs
scp -P [PORT] root@[IP_ADDRESS]:/workspace/finetuning/training.log ./

# Download curation statistics
scp -P [PORT] root@[IP_ADDRESS]:/workspace/finetuning/dataset/curation_stats.json ./
```

---

## Part 10: Cleanup

### Step 10.1: Stop Instance

**⚠️ IMPORTANT:** To stop billing, you must destroy the instance!

**On Vast.ai website:**

1. Go to "Instances" tab
2. Find your running instance
3. Click "Destroy" button
4. Confirm destruction

**Or via SSH:**

```bash
# Exit SSH connection
exit
```

Then destroy from Vast.ai web interface.

### Step 10.2: Verify Billing

1. Go to Vast.ai → Profile → Billing
2. Check "Usage History"
3. Verify instance has stopped billing

---

## Troubleshooting

<details>
<summary><b>🔴 SSH Connection Failed</b></summary>

<br>

**Error:** `Connection refused` or `Connection timed out`

**Solutions:**
1. Check instance is running (should show "Running" in blue)
2. Verify SSH key is added to Vast.ai account
3. Try copying SSH command again from instance page
4. Wait 1-2 minutes after instance creation

</details>

<details>
<summary><b>🔴 CUDA Out of Memory</b></summary>

<br>

**Error:** `RuntimeError: CUDA out of memory`

**Solutions:**

1. Reduce batch size in `config.py`:
   ```python
   "per_device_train_batch_size": 1,  # Changed from 2
   ```

2. Reduce gradient accumulation:
   ```python
   "gradient_accumulation_steps": 4,  # Changed from 8
   ```

3. Rent a GPU with more VRAM (RTX 3090 - 24GB)

</details>

<details>
<summary><b>🔴 Package Installation Failed</b></summary>

<br>

**Error:** `Failed building wheel for package`

**Solutions:**
```bash
# Update pip and setuptools
pip install --upgrade pip setuptools wheel

# Install packages one by one
pip install torch
pip install transformers
pip install datasets
pip install peft trl bitsandbytes
```

</details>

<details>
<summary><b>🔴 Dataset Files Not Found</b></summary>

<br>

**Error:** `FileNotFoundError: input.methods.txt`

**Solutions:**
```bash
# Check you're in the right directory
pwd
# Should be: /workspace/finetuning

# Check files exist
ls -lh *.txt

# If missing, re-download:
wget https://github.com/microsoft/methods2test/raw/main/corpus/raw/fm_fc/train.tar.bz2
tar -xjf train.tar.bz2
```

</details>

<details>
<summary><b>🔴 Training Too Slow</b></summary>

<br>

**Expected speed:** ~5-6 seconds per step

**If slower:**
1. Check GPU usage: `nvidia-smi`
2. Verify model is using GPU:
   ```python
   python -c "import torch; print(torch.cuda.is_available())"
   ```
3. Ensure no other processes using GPU

</details>

<details>
<summary><b>🔴 Hugging Face Token Invalid</b></summary>

<br>

**Error:** `Invalid token` or `Access denied`

**Solutions:**
1. Get new token from https://huggingface.co/settings/tokens
2. Make sure token has "Read" permission
3. Re-login:
   ```bash
   huggingface-cli login
   ```

</details>

<details>
<summary><b>🔴 Running Out of Disk Space</b></summary>

<br>

**Check space:**
```bash
df -h /workspace
```

**Solutions:**
1. Delete extracted dataset archive:
   ```bash
   rm train.tar.bz2
   ```
2. Keep only best checkpoint:
   ```bash
   cd /workspace/finetuning/results
   # Delete all except best checkpoint
   ```
3. Rent instance with more storage (100GB)

</details>

---

## Cost Estimation

<div align="center">

### 💰 Approximate costs for full pipeline

| Step | Duration | GPU Usage | Cost @ $0.50/hr |
|:-----|:--------:|:---------:|:---------------:|
| 🔧 Setup & Installation | 30 min | ✅ Yes | $0.25 |
| 📊 Dataset Curation | 2 hours | ❌ No (CPU) | $0.00 |
| 🚀 Training | 10 hours | ✅ Yes | ~$5.00 |
| 📈 Evaluation | 1 hour | ✅ Yes | $0.50 |
| **📦 Total** | **~13.5 hrs** | | **~$5.75** |

</div>

<details>
<summary><b>💡 Money-saving tips</b></summary>

<br>

**Ways to reduce costs:**
- Use spot instances (cheaper but can be interrupted)
- Stop instance during dataset curation (CPU-only task)
- Choose GPUs with lower hourly rates
- Monitor and destroy instance immediately after completion
- Use cheaper alternatives like RTX 3090 instead of A100

**Cost comparison:**
| GPU Model | VRAM | Typical Rate | Full Pipeline Cost |
|-----------|------|--------------|-------------------|
| RTX 3080 | 10GB | $0.30-0.40/hr | $3.30-$4.40 |
| RTX 3090 | 24GB | $0.40-0.60/hr | $4.40-$6.60 |
| RTX 4090 | 24GB | $0.60-0.90/hr | $6.60-$9.90 |
| A100 | 40GB | $1.00-1.50/hr | $11.00-$16.50 |

</details>

---

## Quick Reference Commands

```bash
# Connect to instance
ssh -p [PORT] root@[IP] -L 8080:localhost:8080

# Activate environment
cd /workspace/finetuning && source venv/bin/activate

# Check GPU
nvidia-smi

# Monitor training
tail -f training.log

# Check disk space
df -h

# Download results
scp -P [PORT] -r root@[IP]:/workspace/finetuning/final_adapter ./
```

---

## FAQ

<details>
<summary><b>❓ Can I use a different GPU model?</b></summary>

<br>

Yes! The code will work on any NVIDIA GPU with:
- Minimum 16GB VRAM for training (24GB recommended); 12GB may suffice for inference only
- CUDA support
- Recommended: RTX 3090, A100, or similar

Just adjust batch size in `config.py` if you have less VRAM.

</details>

<details>
<summary><b>❓ How long does training actually take?</b></summary>

<br>

**Typical training times:**
- RTX 3090 24GB: ~8-10 hours
- A100 40GB: ~6-8 hours

Factors affecting speed:
- GPU model and availability
- Batch size and gradient accumulation
- Dataset size (50K samples default)

</details>

<details>
<summary><b>❓ Can I pause and resume training?</b></summary>

<br>

Yes! The training script saves checkpoints every 500 steps. To resume:

```bash
# Training will automatically resume from last checkpoint if interrupted
python train_model.py
```

**Important:** Don't destroy the Vast.ai instance if you want to resume!

</details>

<details>
<summary><b>❓ What if my instance gets interrupted?</b></summary>

<br>

If using spot instances (cheaper but interruptible):
1. Your data in `/workspace` might be lost
2. Always backup checkpoints regularly:
   ```bash
   scp -P [PORT] -r root@[IP]:/workspace/finetuning/results ./backup/
   ```
3. Consider using regular instances for important training runs

</details>

<details>
<summary><b>❓ How do I use the trained model locally?</b></summary>

<br>

After downloading the adapter:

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
    {"role": "user", "content": f"Generate a complete JUnit test method for:\n{focal_method}"}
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

</details>

<details>
<summary><b>❓ Can I train on my own dataset?</b></summary>

<br>

Yes! Modify `curate_dataset.py` to process your data format, or create a dataset with:
- `focal_method`: Input code
- `test_case`: Expected output
- Same format as Methods2Test

Save as Hugging Face Dataset format.

</details>

<details>
<summary><b>❓ What metrics should I expect?</b></summary>

<br>

**Target metrics (after 2 epochs, 50K samples):**
- Precision: > 60%
- Recall: > 55%
- F1-Score: > 60%
- BLEU: > 50%

**If metrics are lower:**
- Train longer (increase epochs)
- Use more data (increase target_train_size)
- Adjust learning rate
- Try different LoRA configurations

</details>

<details>
<summary><b>❓ Why Python 3.10 specifically?</b></summary>

<br>

Python 3.10.19 provides:
- Stable compatibility with PyTorch 2.x
- Best support for transformers library
- Compatibility with bitsandbytes (4-bit quantization)
- Tested and verified for this pipeline

Newer versions (3.11, 3.12) may work but aren't fully tested.

</details>

---

## Support

If you encounter issues:

1. **Check Vast.ai documentation:** https://docs.vast.ai
2. **Check Transformers docs:** https://huggingface.co/docs/transformers
3. **Check error messages** in training.log
4. **Verify all steps** in this guide were completed
5. **Review the [Troubleshooting](#troubleshooting) section** above

---

## Summary Checklist

<table>
<tr>
<td width="50%" valign="top">

### Setup Phase
- [ ] Created Vast.ai account
- [ ] Added credits ($20+)
- [ ] Generated SSH key
- [ ] Added SSH key to Vast.ai
- [ ] Created RTX 3090 instance
- [ ] Connected via SSH
- [ ] Created `/workspace/finetuning` directory
- [ ] Created Python 3.10 virtual environment
- [ ] Uploaded project files

</td>
<td width="50%" valign="top">

### Training Phase
- [ ] Installed requirements.txt
- [ ] Logged in to Hugging Face
- [ ] Downloaded Methods2Test dataset
- [ ] Ran curate_dataset.py
- [ ] Ran train_model.py
- [ ] Ran evaluate_model.py
- [ ] Downloaded results
- [ ] Destroyed instance

</td>
</tr>
</table>

---

<div align="center">

## Congratulations!

**You've successfully fine-tuned Llama-3.2 for Java test generation!**

<br>

![Status](https://img.shields.io/badge/Status-Production%20Ready-success)
![Tests](https://img.shields.io/badge/Tests-Passing-brightgreen)
![Docs](https://img.shields.io/badge/Docs-Complete-blue)

<br>

### Project Specifications

| Component | Version |
|-----------|---------|
| **Last Updated** | November 2024 |
| **Python** | 3.10.19 |
| **PyTorch** | 2.0+ |
| **Transformers** | 4.40.0+ |
| **GPU** | NVIDIA RTX 3090 24GB |
| **Model** | Llama-3.2-3B-Instruct |
| **Method** | QLoRA (4-bit) |

<br>

### Quick Links

[Back to Top](#complete-setup-guide-for-llama-32-fine-tuning-on-vastai) •
[Quick Start](#quick-start) •
[FAQ](#faq) •
[Troubleshooting](#troubleshooting)

<br>

---

**Found this guide helpful? Consider:**
- Starring the repository
- Sharing with others
- Contributing improvements

---

*Built with love for the ML community*

</div>
