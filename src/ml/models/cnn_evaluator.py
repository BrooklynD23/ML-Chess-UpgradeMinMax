"""
CNN-based chess position evaluator.

Architecture inspired by AlphaZero but simplified for evaluation only.
"""

import torch
import torch.nn as nn
from typing import Dict
from .base_model import BaseChessEvaluator


class ResidualBlock(nn.Module):
    """
    Residual block for deep learning without gradient vanishing.

    Like a highway for gradients - allows the network to learn
    identity mappings when needed, making very deep networks trainable.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity  # Skip connection
        out = self.relu(out)

        return out


class CNNChessEvaluator(BaseChessEvaluator):
    """
    Convolutional Neural Network for chess position evaluation.

    Architecture inspired by AlphaZero but simplified for evaluation only.
    Uses residual blocks to learn deep position patterns.
    """

    def __init__(self, config: Dict = None):
        # Default config
        if config is None:
            config = {
                'num_residual_blocks': 10,
                'num_filters': 256,
                'dropout_rate': 0.3,
                'value_head_hidden': 256
            }

        super().__init__(config)

        num_blocks = config.get('num_residual_blocks', 10)
        num_filters = config.get('num_filters', 256)
        dropout = config.get('dropout_rate', 0.3)
        value_hidden = config.get('value_head_hidden', 256)

        # Input: 15 channels (pieces + features), 8x8 board
        self.input_conv = nn.Sequential(
            nn.Conv2d(15, num_filters, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters),
            nn.ReLU(inplace=True)
        )

        # Residual tower
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(num_filters, num_filters)
            for _ in range(num_blocks)
        ])

        # Policy head (for move suggestions) - optional for future use
        self.policy_head = nn.Sequential(
            nn.Conv2d(num_filters, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 4096),  # All possible moves
            nn.LogSoftmax(dim=1)
        )

        # Value head (for position evaluation)
        self.value_head = nn.Sequential(
            nn.Conv2d(num_filters, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(64, value_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(value_hidden, 1),
            nn.Tanh()  # Output in [-1, 1] range
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returns position evaluation.

        The network processes the position through:
        1. Initial convolution to extract basic patterns
        2. Residual blocks to learn complex interactions
        3. Value head to produce final evaluation

        Args:
            x: Input tensor of shape [B, 15, 8, 8]

        Returns:
            Evaluation tensor of shape [B, 1] in centipawn range
        """
        x = self.input_conv(x)

        for block in self.residual_blocks:
            x = block(x)

        value = self.value_head(x)
        return value * 10000  # Scale to centipawn range

    def get_move_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get move probabilities for the current position.

        This can suggest moves even without search!

        Args:
            x: Input tensor of shape [B, 15, 8, 8]

        Returns:
            Log probabilities for moves [B, 4096]
        """
        x = self.input_conv(x)

        for block in self.residual_blocks:
            x = block(x)

        return self.policy_head(x)

    def extract_features(self, position_tensor: torch.Tensor) -> torch.Tensor:
        """
        Extract intermediate features from the residual tower.

        Args:
            position_tensor: Input tensor [B, 15, 8, 8]

        Returns:
            Feature tensor from last residual block [B, num_filters, 8, 8]
        """
        x = self.input_conv(position_tensor)

        for block in self.residual_blocks:
            x = block(x)

        return x


class LightweightCNNEvaluator(BaseChessEvaluator):
    """
    Lightweight CNN for faster inference.

    Simpler architecture with fewer parameters for deployment on
    resource-constrained environments.
    """

    def __init__(self, config: Dict = None):
        if config is None:
            config = {
                'num_filters': 128,
                'dropout_rate': 0.2
            }

        super().__init__(config)

        num_filters = config.get('num_filters', 128)
        dropout = config.get('dropout_rate', 0.2)

        self.network = nn.Sequential(
            # Input layer
            nn.Conv2d(15, num_filters, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters),
            nn.ReLU(inplace=True),

            # Hidden layers
            nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters),
            nn.ReLU(inplace=True),

            nn.Conv2d(num_filters, num_filters // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters // 2),
            nn.ReLU(inplace=True),

            # Value head
            nn.Conv2d(num_filters // 2, 1, kernel_size=1),
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Tanh()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.network(x) * 10000  # Scale to centipawn range

    def extract_features(self, position_tensor: torch.Tensor) -> torch.Tensor:
        """Extract features from second-to-last layer."""
        # Run through all layers except final Linear
        x = position_tensor
        for layer in self.network[:-3]:
            x = layer(x)
        return x
