"""
PyTorch dataset for chess positions.
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from typing import Optional, Tuple
from .feature_extractor import ChessFeatureExtractor


class ChessDataset(Dataset):
    """
    PyTorch dataset for chess position evaluation.

    Loads chess positions in FEN format with their evaluations
    and converts them to tensors suitable for neural network training.
    """

    def __init__(
        self,
        csv_path: str,
        fen_column: str = 'FEN',
        eval_column: str = 'Evaluation',
        max_samples: Optional[int] = None,
        normalize_eval: bool = True
    ):
        """
        Initialize chess dataset.

        Args:
            csv_path: Path to CSV file with FEN positions and evaluations
            fen_column: Name of column containing FEN strings
            eval_column: Name of column containing evaluations
            max_samples: Maximum number of samples to load (None = all)
            normalize_eval: Whether to normalize evaluations to [-1, 1] range
        """
        # Use pandas nrows to avoid loading the entire CSV when max_samples is provided.
        # This dramatically reduces startup time on very large Kaggle CSVs.
        self.df = pd.read_csv(
            csv_path,
            nrows=max_samples if max_samples is not None else None
        )

        self.fen_column = fen_column
        self.eval_column = eval_column
        self.normalize_eval = normalize_eval

        self.feature_extractor = ChessFeatureExtractor()

        # Calculate normalization parameters
        if self.normalize_eval:
            self.eval_mean = self.df[eval_column].mean()
            self.eval_std = self.df[eval_column].std()

    def __len__(self) -> int:
        """Return number of samples in dataset."""
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample from the dataset.

        Args:
            idx: Index of sample to retrieve

        Returns:
            Tuple of (position_tensor, evaluation_tensor)
        """
        row = self.df.iloc[idx]
        fen = row[self.fen_column]
        evaluation = row[self.eval_column]

        # Convert FEN to tensor
        position_tensor = self.feature_extractor.fen_to_tensor(fen)

        # Normalize evaluation
        if self.normalize_eval:
            # Clamp extreme values and normalize
            evaluation = np.clip(evaluation, -10000, 10000)
            evaluation = evaluation / 10000.0  # Scale to roughly [-1, 1]

        eval_tensor = torch.tensor([evaluation], dtype=torch.float32)

        return position_tensor, eval_tensor

    def get_raw_data(self, idx: int) -> Tuple[str, float]:
        """
        Get raw FEN and evaluation without preprocessing.

        Args:
            idx: Index of sample

        Returns:
            Tuple of (fen_string, evaluation)
        """
        row = self.df.iloc[idx]
        return row[self.fen_column], row[self.eval_column]
