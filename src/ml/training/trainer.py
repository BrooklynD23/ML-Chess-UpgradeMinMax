"""
Training orchestration for chess models.

Includes modern ML best practices:
- Mixed precision training
- Gradient accumulation
- Learning rate scheduling
- Early stopping
- Model checkpointing
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional
import numpy as np
from pathlib import Path
import time


class ChessModelTrainer:
    """
    Orchestrates the training process with modern ML best practices.

    Includes:
    - Mixed precision training for speed
    - Gradient accumulation for large effective batch sizes
    - Learning rate scheduling
    - Early stopping
    - Model checkpointing
    """

    def __init__(
        self,
        model: nn.Module,
        config: Dict,
        checkpoint_dir: str = 'models/checkpoints'
    ):
        """
        Initialize trainer.

        Args:
            model: PyTorch model to train
            config: Training configuration dictionary
            checkpoint_dir: Directory to save checkpoints
        """
        self.model = model
        self.config = config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Move model to device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # Optimizer with weight decay for regularization
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.get('learning_rate', 0.001),
            weight_decay=config.get('weight_decay', 0.01)
        )

        # Cosine annealing for smooth learning rate decay
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=config.get('T_0', 10),
            T_mult=config.get('T_mult', 2)
        )

        # Mixed precision training
        self.use_amp = config.get('use_amp', True) and torch.cuda.is_available()
        if self.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()

        # Loss function
        self.criterion = nn.MSELoss()

        # Training state
        self.epoch = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch with gradient accumulation.

        Gradient accumulation allows us to simulate larger batch sizes
        than what fits in GPU memory - like taking multiple small steps
        before making one big adjustment.

        Args:
            dataloader: Training data loader

        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        epoch_losses = []
        accumulation_steps = self.config.get('gradient_accumulation_steps', 1)

        start_time = time.time()

        for batch_idx, (positions, evaluations) in enumerate(dataloader):
            positions = positions.to(self.device)
            evaluations = evaluations.to(self.device)

            # Mixed precision forward pass
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    predictions = self.model(positions)
                    loss = self.criterion(predictions, evaluations)
                    loss = loss / accumulation_steps
                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
            else:
                predictions = self.model(positions)
                loss = self.criterion(predictions, evaluations)
                loss = loss / accumulation_steps
                loss.backward()

            # Update weights after accumulation
            if (batch_idx + 1) % accumulation_steps == 0:
                if self.use_amp:
                    # Gradient clipping to prevent exploding gradients
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.get('max_grad_norm', 1.0)
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.get('max_grad_norm', 1.0)
                    )
                    self.optimizer.step()

                self.optimizer.zero_grad()

                # Learning rate scheduling
                self.scheduler.step()

            epoch_losses.append(loss.item() * accumulation_steps)

            # Logging
            if batch_idx % self.config.get('log_interval', 100) == 0:
                self.log_training_progress(batch_idx, len(dataloader), epoch_losses)

        epoch_time = time.time() - start_time

        return {
            'loss': np.mean(epoch_losses),
            'learning_rate': self.optimizer.param_groups[0]['lr'],
            'epoch_time': epoch_time
        }

    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Validate model on validation set.

        Args:
            dataloader: Validation data loader

        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        val_losses = []
        mae_errors = []

        with torch.no_grad():
            for positions, evaluations in dataloader:
                positions = positions.to(self.device)
                evaluations = evaluations.to(self.device)

                if self.use_amp:
                    with torch.cuda.amp.autocast():
                        predictions = self.model(positions)
                        loss = self.criterion(predictions, evaluations)
                else:
                    predictions = self.model(positions)
                    loss = self.criterion(predictions, evaluations)

                val_losses.append(loss.item())

                # Calculate MAE
                mae = torch.abs(predictions - evaluations).mean()
                mae_errors.append(mae.item())

        return {
            'val_loss': np.mean(val_losses),
            'val_mae': np.mean(mae_errors)
        }

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        num_epochs: int = 100
    ) -> Dict[str, list]:
        """
        Full training loop with early stopping.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            num_epochs: Number of epochs to train

        Returns:
            Dictionary of training history
        """
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_mae': [],
            'learning_rate': []
        }

        patience = self.config.get('patience', 10)

        for epoch in range(num_epochs):
            self.epoch = epoch

            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)

            # Training
            train_metrics = self.train_epoch(train_loader)
            history['train_loss'].append(train_metrics['loss'])
            history['learning_rate'].append(train_metrics['learning_rate'])

            print(f"Train Loss: {train_metrics['loss']:.4f}")
            print(f"Learning Rate: {train_metrics['learning_rate']:.6f}")
            print(f"Epoch Time: {train_metrics['epoch_time']:.2f}s")

            # Validation
            if val_loader is not None:
                val_metrics = self.validate(val_loader)
                history['val_loss'].append(val_metrics['val_loss'])
                history['val_mae'].append(val_metrics['val_mae'])

                print(f"Val Loss: {val_metrics['val_loss']:.4f}")
                print(f"Val MAE: {val_metrics['val_mae']:.2f} centipawns")

                # Early stopping and checkpointing
                if val_metrics['val_loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['val_loss']
                    self.patience_counter = 0
                    self.save_checkpoint('best_model.pt', is_best=True)
                    # Avoid Unicode checkmark for Windows consoles
                    print("New best model saved!")
                else:
                    self.patience_counter += 1
                    if self.patience_counter >= patience:
                        print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                        break

            # Save periodic checkpoint
            if (epoch + 1) % self.config.get('checkpoint_interval', 5) == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch + 1}.pt')

        return history

    def save_checkpoint(self, filename: str, is_best: bool = False):
        """
        Save model checkpoint.

        Args:
            filename: Name of checkpoint file
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }

        if self.use_amp:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        checkpoint_path = self.checkpoint_dir / filename
        torch.save(checkpoint, checkpoint_path)

        if is_best:
            # Also save to production directory
            prod_path = Path('models/production') / 'chess_evaluator.pt'
            prod_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, prod_path)

    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']

        if self.use_amp and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        print(f"Checkpoint loaded from epoch {self.epoch}")

    def log_training_progress(
        self,
        batch_idx: int,
        total_batches: int,
        losses: list
    ):
        """Log training progress."""
        avg_loss = np.mean(losses[-100:]) if len(losses) > 0 else 0
        progress = (batch_idx + 1) / total_batches * 100
        print(f"  [{batch_idx + 1}/{total_batches}] ({progress:.1f}%) - "
              f"Loss: {avg_loss:.4f}", end='\r')
