# Quick Start Guide - Chess ML Engine

**For the impatient! Get up and running in 5 minutes.**

## 🚀 Fastest Setup (Windows with PowerShell)

```powershell
# 1. Run the automated setup script
.\setup_cuda_windows.ps1

# 2. Test your CUDA setup
python test_cuda_setup.py

# 3. Create a sample dataset (2 minutes)
python scripts/download_dataset.py --create-sample --sample-size 10000

# 4. Train the model (with GPU, ~15-30 minutes)
python scripts/train_model.py --data-path data/chess_evaluations.csv --epochs 50 --batch-size 64

# 5. Start playing!
jupyter notebook Chess_Minimax.ipynb
```

### Using Kaggle credentials (git-ignored)

```powershell
# Place your Kaggle key at project-local path (ignored by git):
#   .\.kaggle\kaggle.json
# Then download real dataset:
python scripts/download_dataset.py --kaggle-dataset "ronakbadhe/chess-evaluations" --output-dir data
```

## 🎮 Three Ways to Use This Project

### 1. Interactive Chess Game (Jupyter Notebook)
```powershell
jupyter notebook Chess_Minimax.ipynb
```
- Play chess against AI
- Compare traditional vs ML evaluation
- Visual board with drag-and-drop

### 2. REST API Server
```powershell
uvicorn src.api.app:app --reload
```
- Access at: http://localhost:8000
- API docs: http://localhost:8000/docs
- Evaluate positions remotely

### 3. Python Library
```python
from src.ml.inference.engine import ChessInferenceEngine

engine = ChessInferenceEngine(model_path="models/production/chess_evaluator.pt")
evaluation = engine.evaluate_position(board.fen())
print(f"Position evaluation: {evaluation} centipawns")
```

## 📦 Installation Commands

### Prerequisites
- Python 3.8+
- NVIDIA GPU (for CUDA)
- CUDA Toolkit 11.8 or 12.1

### Full Install Steps
```powershell
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install PyTorch with CUDA 11.8 (or 12.1)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 3. Install project dependencies
pip install -r requirements.txt

# 4. Install extras for notebooks and training
pip install jupyter ipywidgets tensorboard tqdm
```

## ✅ Verify CUDA Setup

Run this quick test:
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```

Or use the comprehensive test:
```powershell
python test_cuda_setup.py
```

## 🎯 Common Commands Cheat Sheet

| Task | Command |
|------|---------|
| **Activate environment** | `.\venv\Scripts\Activate.ps1` |
| **Create dataset** | `python scripts/download_dataset.py --create-sample` |
| **Train model** | `python scripts/train_model.py --data-path data/chess_evaluations.csv` |
| **Start API** | `uvicorn src.api.app:app --reload` |
| **Open notebook** | `jupyter notebook Chess_Minimax.ipynb` |
| **Test CUDA** | `python test_cuda_setup.py` |

## 🛠️ Troubleshooting

### "CUDA not available"
```powershell
# Reinstall PyTorch with correct CUDA version
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### "Out of Memory"
```powershell
# Use smaller batch size
python scripts/train_model.py --batch-size 32 ...
```

### "Module not found"
```powershell
# Make sure venv is activated
.\venv\Scripts\Activate.ps1
# Then reinstall
pip install -r requirements.txt
```

## 📊 What You Get

After training, you'll have:
- ✅ Trained model in `models/production/chess_evaluator.pt`
- ✅ Neural network that evaluates chess positions
- ✅ REST API server for integration
- ✅ Interactive notebook for playing

## 🎓 Next Steps

1. **Train longer** → Better model performance
   ```powershell
   python scripts/train_model.py --epochs 100 --batch-size 128
   ```

2. **Use real data** → More accurate evaluations
   ```powershell
   python scripts/download_dataset.py --kaggle-dataset "ronakbadhe/chess-evaluations"
   ```

3. **Experiment** → Try different architectures
   ```powershell
   python scripts/train_model.py --num-residual-blocks 15 --num-filters 384
   ```

## 📚 Need More Help?

- **CUDA Setup:** See `CUDA_SETUP_GUIDE.md`
- **Full Documentation:** See `README.md`
- **Architecture Details:** See `claude.md.md`

---

**Happy training! 🚀♟️**
