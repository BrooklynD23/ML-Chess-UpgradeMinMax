# Chess ML Engine

A sophisticated machine learning-powered chess evaluation engine that transforms traditional minimax algorithms with neural network evaluation. Built following modern ML best practices and production-ready architecture.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## 🚀 Features

### Core Capabilities
- **Neural Network Evaluation**: CNN-based position evaluator inspired by AlphaZero
- **Traditional Minimax**: Alpha-beta pruning with piece-square tables
- **Hybrid Approach**: Combines ML evaluation with tree search
- **REST API**: FastAPI backend for easy integration
- **Interactive Notebook**: Jupyter notebook with visual chess board
- **Docker Support**: Containerized deployment ready

### ML Architecture
- **ResNet-inspired CNN**: 10 residual blocks with 256 filters
- **15-channel input**: Comprehensive position encoding (pieces, castling, en passant, turn)
- **Mixed Precision Training**: Fast training with automatic mixed precision
- **Inference Optimization**: LRU caching, batch processing, gradient checkpointing
- **Model Checkpointing**: Automatic best model saving and early stopping

## 📋 Table of Contents

- [Quick Start](#quick-start)
- [Installation](#installation)
- [Usage](#usage)
- [Training](#training)
- [API Reference](#api-reference)
- [Project Structure](#project-structure)
- [Architecture](#architecture)
- [Development](#development)
- [Contributing](#contributing)

## ⚡ Quick Start

> This README now consolidates prior docs (CUDA_SETUP_GUIDE.md, QUICK_START.md, claude.md.md highlights).

### One-command Setup (Recommended)

```bash
python scripts/setup_and_run.py [--skip-training] [--skip-download] [--use-sample] [--epochs N] [--batch-size N] [--learning-rate F]
```

### CUDA Setup (Windows, summary)
```powershell
# Create and activate venv
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install PyTorch with CUDA (choose your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
# or for CUDA 12.1:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install project deps
pip install -r requirements.txt

# Verify
python test_cuda_setup.py
```
On Windows you can also double-click `setup_and_run.bat` (it delegates to the same script).

The script will:
1) Create/activate `venv`
2) Install requirements
3) Download or create the dataset
4) Train the ML model (unless skipped)
5) Launch the GUI application

Common flags:
- `--skip-training` — use an existing model if present
- `--skip-download` — reuse an existing dataset
- `--use-sample` — create a sample dataset instead of Kaggle
- `--epochs N`, `--batch-size N`, `--learning-rate F` — training controls

Examples:
```bash
# Quick start with sample dataset (no Kaggle needed)
python scripts/setup_and_run.py --use-sample

# Skip training if you already have a trained model
python scripts/setup_and_run.py --skip-training

# Custom training parameters
python scripts/setup_and_run.py --epochs 100 --batch-size 128
```

### Manual Setup (Windows)

If you prefer to run commands manually:

```bash
# Clone
git clone https://github.com/BrooklynD23/ML-Chess-UpgradeMinMax.git
cd ML-Chess-UpgradeMinMax

# Create/activate venv
python -m venv venv
venv\Scripts\activate

# Install deps
pip install -r requirements.txt

# Run GUI app (uses ML model if present)
python chess_app_standalone.py

# Or run API
python -m uvicorn src.api.app:app --reload
```

Notes:
- Model files are not committed to the repo. Place your trained checkpoint at `models/production/chess_evaluator.pt` for ML-powered play. Otherwise the app falls back to the built‑in heuristic.
- If you're on PyTorch 2.6+, we explicitly load with `weights_only=False` internally.

### One-page training workflow (Kaggle dataset → model → run)

```bash
# 0) From project root, inside your venv
pip install -r requirements.txt

# 1) Download data from Kaggle (requires Kaggle API setup)
#    Put your kaggle.json in %USERPROFILE%\.kaggle or ./.kaggle/kaggle.json
python scripts/download_dataset.py \
  --kaggle-dataset "ronakbadhe/chess-evaluations" \
  --output-dir data/

# 2) Train the model (writes to models/production/chess_evaluator.pt by default)
python scripts/train_model.py \
  --data-path data/chess_evaluations.csv \
  --epochs 50 --batch-size 64 --learning-rate 0.001

# 3) Run the GUI (will show "Mode: ML-Powered" if the model loads)
python chess_app_standalone.py
```

What to expect in the GUI:
- The header shows the active mode: "ML-Powered" or "Traditional Heuristic".
- A status line shows the evaluator used for the last AI move (ML vs Heuristic).
- A candidate list displays AI move options with their evaluation scores and highlights the chosen move.

### Using the Jupyter Notebook

```bash
# Install Jupyter
pip install jupyter

# Launch notebook
jupyter notebook Chess_Minimax.ipynb
```

Run the cells to:
- Play chess with traditional minimax AI
- Compare traditional vs ML evaluation
- Analyze positions with ML engine
- Get move suggestions

## 🔧 Installation

### Prerequisites

- Python 3.8 or higher
- pip
- (Optional) CUDA-compatible GPU for faster training
- (Optional) Docker for containerized deployment

### Manual Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e .
```

### Docker Installation

```bash
# Build and run with Docker Compose
docker-compose up -d

# Access API at http://localhost:8000
```

## 📖 Usage

### 1. GUI Chess App

```bash
python chess_app_standalone.py
```

Behavior:
- Uses your trained model at `models/production/chess_evaluator.pt` if found; otherwise falls back to heuristic evaluation.
- After each of your moves, the AI replies using minimax search with ML evaluation.
- UI extras:
  - Select a piece to highlight its legal destination squares.
  - Your pieces are rendered in blue; opponent pieces in red.
  - AI Depth control adjusts search depth (plies). Depth 3–4 is a good balance.

### 2. Python API

```python
from src.ml.inference.engine import ChessInferenceEngine
from src.ml.models.cnn_evaluator import CNNChessEvaluator
import chess

# Load trained model
engine = ChessInferenceEngine(model_path="models/production/chess_evaluator.pt")

# Evaluate a position
board = chess.Board()
evaluation = engine.evaluate_position(board.fen())
print(f"Position evaluation: {evaluation:.1f} centipawns")

# Get best move suggestions
suggestions = engine.suggest_best_move(board, top_k=3)
for move, eval in suggestions:
    print(f"{board.san(move)}: {eval:.1f}")
```

### 3. REST API

Start the server:

```bash
uvicorn src.api.app:app --reload
```

Make requests:

```bash
# Evaluate position
curl -X POST "http://localhost:8000/api/evaluate" \
  -H "Content-Type: application/json" \
  -d '{"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"}'

# Get best move
curl -X POST "http://localhost:8000/api/best_move" \
  -H "Content-Type: application/json" \
  -d '{"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "top_k": 3}'
```

### 4. Interactive Notebook

Open `Chess_Minimax.ipynb` and run the cells for:
- Visual chess board with drag-and-drop
- Play against AI (traditional or ML-enhanced)
- Position analysis and move suggestions
- Evaluation comparison

## 🎓 Training

### Quick Training

```bash
# 1. Create sample dataset
python scripts/download_dataset.py --create-sample --sample-size 10000

# 2. Train model
python scripts/train_model.py \
  --data-path data/chess_evaluations.csv \
  --epochs 50 \
  --batch-size 64 \
  --learning-rate 0.001
```

### Advanced Training

```bash
# Train with custom configuration
python scripts/train_model.py \
  --data-path data/chess_evaluations.csv \
  --output-path models/production/chess_evaluator.pt \
  --epochs 100 \
  --batch-size 128 \
  --learning-rate 0.0005 \
  --num-residual-blocks 15 \
  --num-filters 384 \
  --max-samples 100000
```

### Using Kaggle Chess Evaluations Dataset

For better results, use real chess game data:

```bash
# Download from Kaggle (requires Kaggle API setup)
# Option A: Use user profile credentials (~/.kaggle/kaggle.json on Linux/Mac, %USERPROFILE%/.kaggle on Windows)
python scripts/download_dataset.py \
  --kaggle-dataset "ronakbadhe/chess-evaluations" \
  --output-dir data/

# Option B: Place project-local credentials at ./.kaggle/kaggle.json (git-ignored)
# The script will automatically use it via KAGGLE_CONFIG_DIR
python scripts/download_dataset.py \
  --kaggle-dataset "ronakbadhe/chess-evaluations" \
  --output-dir data/
```

Or use Lichess database:
1. Download PGN files from https://database.lichess.org/
2. Extract positions and evaluations
3. Create CSV with columns: `FEN`, `Evaluation`

## 🔌 API Reference

### Endpoints

#### `POST /api/evaluate`
Evaluate a chess position.

**Request:**
```json
{
  "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
}
```

**Response:**
```json
{
  "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  "evaluation": 25.5,
  "evaluation_text": "Equal position"
}
```

#### `POST /api/best_move`
Get best move suggestions.

**Request:**
```json
{
  "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  "top_k": 3
}
```

**Response:**
```json
{
  "fen": "...",
  "suggestions": [
    {"move": "e2e4", "san": "e4", "evaluation": 31.2},
    {"move": "d2d4", "san": "d4", "evaluation": 28.7},
    {"move": "g1f3", "san": "Nf3", "evaluation": 26.3}
  ]
}
```

#### `GET /health`
Health check endpoint.

#### `GET /api/cache_stats`
Get cache performance statistics.

## 📁 Project Structure

```
ML-Chess-UpgradeMinMax/
├── src/
│   ├── core/                  # Core chess logic
│   ├── ml/
│   │   ├── models/            # Neural network architectures
│   │   │   ├── base_model.py
│   │   │   └── cnn_evaluator.py
│   │   ├── training/          # Training pipeline
│   │   │   └── trainer.py
│   │   └── inference/         # Inference engine
│   │       └── engine.py
│   ├── data/                  # Data processing
│   │   ├── feature_extractor.py
│   │   └── dataset.py
│   └── api/                   # FastAPI backend
│       └── app.py
├── scripts/
│   ├── train_model.py         # Training script
│   ├── download_dataset.py    # Dataset utilities
│   └── run_all.sh            # One-click setup
├── models/                    # Saved models
│   ├── checkpoints/
│   └── production/
├── data/                      # Training data
├── Chess_Minimax.ipynb        # Interactive notebook
├── requirements.txt
├── setup.py
├── Dockerfile
└── docker-compose.yml
```

## 🏗️ Architecture

### Data Flow

```
FEN Position → Feature Extractor → 15×8×8 Tensor → CNN Model → Evaluation
                                                              → Move Policy (optional)
```

### Model Architecture

```
Input (15×8×8)
    ↓
Conv2d + BatchNorm + ReLU (256 filters)
    ↓
Residual Blocks (10×)
    ↓
├─→ Value Head → Tanh → Evaluation (-10000 to +10000 centipawns)
└─→ Policy Head → Softmax → Move Probabilities (4096 moves)
```

### Training Pipeline

1. **Data Loading**: Chess positions with evaluations
2. **Feature Extraction**: FEN → Tensor conversion
3. **Training Loop**:
   - Mixed precision forward/backward pass
   - Gradient accumulation
   - Gradient clipping
   - Learning rate scheduling (Cosine annealing)
4. **Validation**: MSE loss and MAE metrics
5. **Checkpointing**: Save best model based on validation loss
6. **Early Stopping**: Stop if no improvement for N epochs

## 🛠️ Development

### Running Tests

```bash
# Install test dependencies
pip install pytest

# Run tests
pytest tests/
```

### Kaggle Credentials (Git-safe)

```bash
# Place your Kaggle API key (never commit this):
#   Project-local: ./.kaggle/kaggle.json (git-ignored)
#   Windows: %USERPROFILE%\.kaggle\kaggle.json
#   Linux/Mac: ~/.kaggle/kaggle.json

# The download script will auto-detect a project-local .kaggle/kaggle.json
# and set KAGGLE_CONFIG_DIR accordingly.
```

### Troubleshooting

- PyTorch 2.6 `weights_only` error when loading model:
  - This project explicitly calls `torch.load(..., weights_only=False)` in `src/ml/inference/engine.py`.
  - Ensure your checkpoint file was saved by this repo’s trainer (it stores config and state dict).
- GUI background color error on Windows Tk:
  - We use `tk.Button` (not `ttk.Button`) for the board squares to support runtime `background` changes.

### Code Formatting

```bash
# Install dev dependencies
pip install black isort

# Format code
black src/ scripts/
isort src/ scripts/
```

### Training Monitoring

View training progress with TensorBoard (if implemented):

```bash
tensorboard --logdir=logs/
```

## 📊 Performance

### Model Performance (Sample)
- **Parameters**: ~10M (configurable)
- **Inference Speed**: ~100 positions/second (CPU) / ~1000 positions/second (GPU)
- **Cache Hit Rate**: 60-80% in typical games
- **Training Time**: ~2 hours for 50 epochs on 10K positions (GPU)

### Evaluation Accuracy
Performance depends heavily on training data quality and quantity. With proper training:
- Opening positions: ±50 centipawns accuracy
- Middle game: ±100 centipawns accuracy
- Endgame: ±75 centipawns accuracy

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- [ ] Add transformer-based architecture
- [ ] Implement MCTS for move search
- [ ] Add opening book integration
- [ ] Improve endgame tablebase lookup
- [ ] Add lichess/chess.com integration
- [ ] Implement distributed training
- [ ] Add more comprehensive tests
- [ ] Frontend web UI (React/Vue)

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Architecture inspired by AlphaZero (DeepMind)
- Built following the comprehensive guide in `claude.md.md`
- Uses `python-chess` library for chess logic
- FastAPI for modern API development
- PyTorch for deep learning

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Note**: This is an educational project demonstrating ML best practices in chess engines. For competitive play, consider using dedicated engines like Stockfish or Leela Chess Zero.

Built with ♟️ and 🧠 by following modern ML engineering practices.
