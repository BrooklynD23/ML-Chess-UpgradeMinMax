"""
Base model architecture for chess evaluation.
"""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from typing import Dict, Tuple


class BaseChessEvaluator(nn.Module, ABC):
    """
    Abstract base class for all chess evaluation models.

    This establishes a contract that all evaluators must follow,
    ensuring consistency across different model architectures.
    """

    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @abstractmethod
    def forward(self, position_tensor: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.

        Args:
            position_tensor: Batch of position tensors [B, C, H, W]

        Returns:
            Evaluation scores tensor [B, 1]
        """
        pass

    @abstractmethod
    def extract_features(self, position_tensor: torch.Tensor) -> torch.Tensor:
        """
        Extract intermediate features for analysis.

        This is useful for:
        - Understanding what patterns the model learned
        - Transfer learning to other chess tasks
        - Debugging model behavior
        """
        pass

    def predict_with_uncertainty(
        self,
        position_tensor: torch.Tensor,
        mc_samples: int = 10
    ) -> Tuple[float, float]:
        """
        Predict with uncertainty estimation using Monte Carlo dropout.

        Args:
            position_tensor: Single position tensor [C, H, W]
            mc_samples: Number of Monte Carlo samples

        Returns:
            (evaluation, uncertainty) tuple
        """
        # Add batch dimension if needed
        if position_tensor.dim() == 3:
            position_tensor = position_tensor.unsqueeze(0)

        self.train()  # Enable dropout
        predictions = []

        with torch.no_grad():
            for _ in range(mc_samples):
                pred = self.forward(position_tensor)
                predictions.append(pred)

        predictions = torch.stack(predictions)
        mean = predictions.mean()
        std = predictions.std()

        self.eval()  # Return to eval mode

        return mean.item(), std.item()

    def count_parameters(self) -> int:
        """Count number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
