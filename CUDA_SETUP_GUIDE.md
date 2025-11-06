# CUDA GPU Setup and Running Guide for Windows

This guide will help you set up and run the Chess ML Engine with CUDA GPU acceleration on Windows.

## 📋 Prerequisites

1. **NVIDIA GPU** with CUDA support (Compute Capability 3.5 or higher)
2. **Python 3.8+** installed
3. **Git** (optional, for cloning)
4. **CUDA Toolkit** and **cuDNN** (for PyTorch)

---

## 🔧 Step-by-Step Setup

### Step 1: Install CUDA Toolkit (if not already installed)

1. **Check your CUDA version:**
   - Open Command Prompt and type: `nvcc --version`
   - If installed, note the version (e.g., CUDA 11.8, 12.1)
   - If not installed, download from https://developer.nvidia.com/cuda-downloads

2. **Recommended CUDA versions:**
   - CUDA 11.8 (most compatible)
   - CUDA 12.1 (latest, better performance)

3. **Download and install:**
   - Use Windows x86_64 installer
   - Run the installer and follow prompts
   - **Important:** Note the installation path (usually `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.x`)

### Step 2: Install cuDNN (Optional but Recommended)

1. Download cuDNN from: https://developer.nvidia.com/cudnn
2. Extract the archive
3. Copy files from cuDNN to your CUDA installation:
   - `bin\*` → `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.x\bin`
   - `include\*` → `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.x\include`
   - `lib\*` → `C:\Program Files\NVIDIA GPU Computing别再\CUDA\v11.x\lib`

### Step 3: Set Up Python Environment

Open **PowerShell** in your project directory:

```powershell
# Navigate to project directory
cd C:\Users\Danny\Documents\GitHub\ML-Chess-UpgradeMinMax

# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1
```

**Note:** If you get an execution policy error, run:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Step 4: Install PyTorch with CUDA Support

The key is to install the **correct PyTorch version** for your CUDA version.

**For CUDA 11.8:**
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**For CUDA 12.1:**
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**For CPU only (not recommended for GPU):**
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Step 5: Verify CUDA Installation

Create a test file `test_cuda.py`:

```python
import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print(f"GPU count: {torch.cuda.device_count()}")
else:
    print("⚠️  CUDA not available! Using CPU instead.")
```

Run it:
```powershell
python test_cuda.py
```

**Expected output:**
```
PyTorch version: 2.x.x+cu118
CUDA available: True
CUDA version: 11.8
GPU name: NVIDIA GeForce RTX 3060
GPU count: 1
```

✅ If you see `CUDA available: True`, you're good to go!

### Step 6: Install Project Dependencies

```powershell
# Install all project dependencies
pip install -r requirements.txt
```

The `requirements.txt` already includes PyTorch, but we installed it separately to get the CUDA version.

### Step 7: Install Additional Development Tools

```powershell
# For Jupyter notebook support
pip install jupyter ipywidgets ipython

# For training monitoring
pip install tensorboard tqdm

# For dataset download (optional)
pip install kaggle
```

---

## 🚀 Running the Project

### Option 1: Quick Setup Script (Recommended for First Run)

```powershell
# Make sure you're in the project directory and venv is activated
.\venv\Scripts\Activate.ps1

# Create sample dataset
python scripts/download_dataset.py --create-sample --sample-size 10000

# Train the model (will use GPU automatically!)
python scripts/train_model.py `
    --data-path data/chess_evaluations.csv `
    --epochs 50 `
    --batch-size 64 `
    --learning-rate 0.001 `
    --device cuda
```

**Note:** Use backticks (`) for line continuation in PowerShell.

### Option 2: Use the Automated Script

The project includes a bash script, but on Windows, you'll need to run steps manually or use WSL.

### Option 3: Run Interactive Notebook

```powershell
# Start Jupyter
jupyter notebook Chess_Minimax.ipynb
```

This will open in your browser where you can:
- Play chess against AI
- Use ML-enhanced evaluation
- Analyze positions

### Option 4: Start the REST API

```powershell
# Start FastAPI server
uvicorn src.api.app:app --reload

# Server will be at http://localhost:8000
# API docs at http://localhost:8000/docs
```

---

## 🎮 How to Verify GPU is Being Used

### During Training

Watch for these indicators:

```
Device: cuda
CUDA available: True
Training on GPU...
```

### Check GPU Usage

Open **Task Manager** (Ctrl+Shift+Esc):
1. Go to **Performance** tab
2. Select **GPU**
3. During training, you should see:
   - High GPU utilization (%)
   - Memory usage (e.g., 2GB / 12GB)
   - Active compute processes

### Python Check During Runtime

```python
import torch

# Check if tensors are on GPU
x = torch.randn(100, 100)
x_gpu = x.cuda()

print(x_gpu.device)  # Should print: cuda:0
print(torch.cuda.current_device())  # Should print: 0
```

---

## 🛠️ Troubleshooting

### Problem: CUDA not available / torch.cuda.is_available() returns False

**Solutions:**
1. **PyTorch CUDA version mismatch:**
   ```powershell
   pip uninstall torch torchvision torchaudio
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

2. **Check NVIDIA drivers:**
   ```powershell
   nvidia-smi
   ```
   Update drivers if needed: https://www.nvidia.com/drivers

3. **Verify CUDA path in environment:**
   - Check if CUDA is in PATH
   - Restart PowerShell after CUDA installation

### Problem: Out of Memory (OOM) errors during training

**Solutions:**
1. Reduce batch size:
   ```powershell
   python scripts/train_model.py --batch-size 32 ...  # Instead of 64
   ```

2. Limit samples:
   ```powershell
   python scripts/train_model.py --max-samples 5000 ...
   ```

### Problem: Slow training even with GPU

**Solutions:**
1. Check if using mixed precision (should be automatic):
   - The trainer uses AMP by default with CUDA
   - Look for "Mixed precision training enabled" in logs

2. Increase batch size (if memory allows):
   ```powershell
   python scripts/train_model.py --batch-size 128 ...
   ```

3. Use pin_memory (already enabled in the code):
   - Check `pin_memory=True` in DataLoader

### Problem: Import errors

**Solutions:**
1. Ensure virtual environment is activated:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

2. Install missing packages:
   ```powershell
   pip install -r requirements.txt
   ```

3. For development mode:
   ```powershell
   pip install -e .
   ```

---

## 📊 Performance Expectations

### Training Speed (approximate)

| Hardware | Dataset Size | Time |
|----------|--------------|------|
| RTX 3060 (6GB) | 10K positions | ~15 min |
| RTX 3080 (10GB) | 10K positions | ~8 min |
| RTX 4090 (24GB) | 10K positions | ~4 min |
| CPU only | 10K positions | ~45 min |

### Batch Size Recommendations

| GPU Memory | Recommended Batch Size |
|------------|----------------------|
| 4GB | 32 |
| 6GB | 64 |
| 8GB | 128 |
| 12GB+ | 256 |

---

## 🎯 Quick Start Commands Summary

```powershell
# 1. Activate environment
.\venv\Scripts\Activate.ps1

# 2. Create dataset
python scripts/download_dataset.py --create-sample --sample-size 10000

# 3. Train model (with GPU)
python scripts/train_model.py --data-path data/chess_evaluations.csv --epochs 50 --batch-size 64

# 4. Start API server
uvicorn src.api.app:app --reload

# 5. Open notebook
jupyter notebook Chess_Minimax.ipynb
```

---

## 📚 Next Steps

1. **Train for longer:** Increase `--epochs` for better model
2. **Use real data:** Download from Kaggle or Lichess
3. **Experiment with model:** Adjust `--num-residual-blocks` and `--num-filters`
4. **Monitor training:** Use TensorBoard to visualize training
5. **Deploy:** Use Docker for production deployment

---

## 💡 Tips

- **Memory management:** If you run out of GPU memory, reduce batch size
- **Multi-GPU:** The code can be extended for multi-GPU training with DataParallel
- **Checkpointing:** Models are auto-saved during training, so you can resume
- **Early stopping:** The trainer stops automatically if no improvement
- **Mixed precision:** Enabled by default for 2x speedup on modern GPUs

---

## 🆘 Need Help?

- Check the main README.md for general information
- Review `claude.md.md` for architecture details
- Open an issue on GitHub
- Check PyTorch documentation: https://pytorch.org/docs/

 Все лучше! Happy training! 🚀♟️
