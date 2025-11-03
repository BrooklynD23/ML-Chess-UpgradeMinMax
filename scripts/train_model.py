#!/usr/bin/env python3
"""
Training script for chess evaluation model.

Usage:
    python scripts/train_model.py --data-path data/chess_evaluations.csv --epochs 50
"""

import argparse
import torch
from torch.utils.data import DataLoader, random_split
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml.models.cnn_evaluator import CNNChessEvaluator
from src.ml.training.trainer import ChessModelTrainer
from src.data.dataset import ChessDataset


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train chess evaluation model')

    parser.add_argument(
        '--data-path',
        type=str,
        required=True,
        help='Path to training data CSV file'
    )
    parser.add_argument(
        '--output-path',
        type=str,
        default='models/production/chess_evaluator.pt',
        help='Path to save trained model'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=64,
        help='Batch size for training'
    )
    parser.add_argument(
        '--num-workers',
        type=int,
        default=0,
        help='DataLoader worker processes (use 0 on Windows to avoid hang)'
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=0.001,
        help='Learning rate'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use (cuda/cpu)'
    )
    parser.add_argument(
        '--val-split',
        type=float,
        default=0.2,
        help='Validation split ratio'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='Maximum number of samples to use'
    )
    parser.add_argument(
        '--num-residual-blocks',
        type=int,
        default=10,
        help='Number of residual blocks in model'
    )
    parser.add_argument(
        '--num-filters',
        type=int,
        default=256,
        help='Number of filters in convolutional layers'
    )

    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()

    print("=" * 60)
    print("Chess ML Model Training")
    print("=" * 60)
    print(f"Data path: {args.data_path}")
    print(f"Output path: {args.output_path}")
    print(f"Device: {args.device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print("=" * 60)

    # Check if data exists
    if not Path(args.data_path).exists():
        print(f"\nError: Data file not found at {args.data_path}")
        print("\nPlease download the dataset first using:")
        print("  python scripts/download_dataset.py")
        print("\nOr create a CSV file with columns: FEN, Evaluation")
        return

    # Load dataset
    print("\nLoading dataset...")
    # On Windows, large CSVs plus multiple DataLoader workers can appear to hang
    # if spawn start method competes with heavy CPU parsing. Recommend smaller
    # initial sample for a smoke run.
    if args.max_samples is None and sys.platform.startswith('win'):
        print("Hint: For faster first run on Windows, add --max-samples 10000 and --num-workers 0")
    dataset = ChessDataset(
        csv_path=args.data_path,
        max_samples=args.max_samples,
        normalize_eval=True
    )
    print(f"Loaded {len(dataset)} positions")

    # Split into train/val
    val_size = int(len(dataset) * args.val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    print(f"Training set: {len(train_dataset)} positions")
    print(f"Validation set: {len(val_dataset)} positions")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if args.device == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if args.device == 'cuda' else False
    )

    # Create model
    print("\nCreating model...")
    model_config = {
        'num_residual_blocks': args.num_residual_blocks,
        'num_filters': args.num_filters,
        'dropout_rate': 0.3,
        'value_head_hidden': 256
    }
    model = CNNChessEvaluator(config=model_config)
    print(f"Model parameters: {model.count_parameters():,}")

    # Create trainer
    training_config = {
        'learning_rate': args.learning_rate,
        'weight_decay': 0.01,
        'T_0': 10,
        'T_mult': 2,
        'use_amp': args.device == 'cuda',
        'gradient_accumulation_steps': 1,
        'max_grad_norm': 1.0,
        'log_interval': 50,
        'patience': 10,
        'checkpoint_interval': 5
    }
    trainer = ChessModelTrainer(model, training_config)

    # Train
    print("\nStarting training...")
    print("=" * 60)
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs
    )

    # Save final model
    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Best validation loss: {trainer.best_val_loss:.4f}")
    print(f"Model saved to: {args.output_path}")

    # Print final statistics
    if len(history['val_loss']) > 0:
        print(f"\nFinal metrics:")
        print(f"  Train loss: {history['train_loss'][-1]:.4f}")
        print(f"  Val loss: {history['val_loss'][-1]:.4f}")
        print(f"  Val MAE: {history['val_mae'][-1]:.2f} centipawns")

    print("\nTo use this model:")
    print("  1. Start the API server: python -m uvicorn src.api.app:app --reload")
    print("  2. Or use in notebook: Check Chess_Minimax.ipynb")


if __name__ == '__main__':
    main()
