"""
Feature extraction for chess positions.

Converts FEN positions to numerical feature vectors for ML models.
"""

import torch
import chess
import numpy as np
from typing import Dict, Tuple


class ChessFeatureExtractor:
    """
    Converts FEN positions to numerical feature vectors for ML models.

    The FEN notation is like a compressed photograph of a chess position.
    We need to "decompress" it into a format that neural networks can understand,
    similar to how we convert images to pixel arrays.
    """

    def __init__(self):
        """
        Initialize the feature extractor with encoding schemes.

        Feature dimensions:
        - Piece placement: 8x8x12 (6 piece types × 2 colors)
        - Castling rights: 4 binary features
        - En passant: 8 binary features (file availability)
        - Turn: 1 binary feature
        - Move counters: 2 normalized floats
        """
        self.piece_encoding = {
            'P': 0, 'N': 1, 'B': 2, 'R': 3, 'Q': 4, 'K': 5,  # White
            'p': 6, 'n': 7, 'b': 8, 'r': 9, 'q': 10, 'k': 11  # Black
        }

    def fen_to_tensor(self, fen: str) -> torch.Tensor:
        """
        Convert FEN string to multi-channel tensor representation.

        Args:
            fen: FEN string representing chess position

        Returns:
            Tensor of shape (15, 8, 8) with channels:
            - Channels 0-11: One-hot piece encodings
            - Channel 12: Castling rights map
            - Channel 13: En passant possibilities
            - Channel 14: Additional features (turn, counters)
        """
        board = chess.Board(fen)

        # Initialize tensor: 15 channels, 8x8 board
        tensor = torch.zeros((15, 8, 8), dtype=torch.float32)

        # Encode piece positions (channels 0-11)
        for square, piece in board.piece_map().items():
            rank = chess.square_rank(square)
            file = chess.square_file(square)
            channel = self.piece_encoding[piece.symbol()]
            tensor[channel, rank, file] = 1.0

        # Encode castling rights (channel 12)
        # Spread castling availability across king and rook squares
        if board.has_kingside_castling_rights(chess.WHITE):
            tensor[12, 0, 4:8] = 0.5  # White kingside
        if board.has_queenside_castling_rights(chess.WHITE):
            tensor[12, 0, 0:5] = 0.5  # White queenside
        if board.has_kingside_castling_rights(chess.BLACK):
            tensor[12, 7, 4:8] = 0.5  # Black kingside
        if board.has_queenside_castling_rights(chess.BLACK):
            tensor[12, 7, 0:5] = 0.5  # Black queenside

        # Encode en passant (channel 13)
        if board.ep_square is not None:
            ep_file = chess.square_file(board.ep_square)
            ep_rank = chess.square_rank(board.ep_square)
            tensor[13, ep_rank, ep_file] = 1.0

        # Encode additional features (channel 14)
        # Fill with turn indicator
        tensor[14, :, :] = 1.0 if board.turn == chess.WHITE else 0.0

        # Add normalized move counters in corners
        tensor[14, 0, 0] = min(board.halfmove_clock / 100.0, 1.0)
        tensor[14, 0, 7] = min(board.fullmove_number / 200.0, 1.0)

        return tensor

    def extract_advanced_features(self, fen: str) -> Dict[str, torch.Tensor]:
        """
        Extract advanced features for sophisticated models.

        Features include:
        - Piece mobility maps
        - Attack/defense matrices
        - Pawn structure analysis
        - King safety metrics
        - Material imbalance vectors
        """
        board = chess.Board(fen)
        features = {}

        # Basic tensor
        features['base'] = self.fen_to_tensor(fen)

        # Mobility map (how many squares each piece can move to)
        mobility = torch.zeros((2, 8, 8), dtype=torch.float32)
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece is not None:
                # Count legal moves from this square
                moves_from = [m for m in board.legal_moves if m.from_square == square]
                rank = chess.square_rank(square)
                file = chess.square_file(square)
                channel = 0 if piece.color == chess.WHITE else 1
                mobility[channel, rank, file] = len(moves_from) / 27.0  # Normalize (max ~27 for queen)
        features['mobility'] = mobility

        # Attack map (squares under attack by each color)
        attack_map = torch.zeros((2, 8, 8), dtype=torch.float32)
        for square in chess.SQUARES:
            rank = chess.square_rank(square)
            file = chess.square_file(square)
            if board.is_attacked_by(chess.WHITE, square):
                attack_map[0, rank, file] = 1.0
            if board.is_attacked_by(chess.BLACK, square):
                attack_map[1, rank, file] = 1.0
        features['attacks'] = attack_map

        # Material count
        material = torch.zeros(12, dtype=torch.float32)
        for square, piece in board.piece_map().items():
            channel = self.piece_encoding[piece.symbol()]
            material[channel] += 1
        features['material'] = material

        return features

    def batch_fen_to_tensor(self, fens: list) -> torch.Tensor:
        """
        Convert batch of FEN strings to tensor batch.

        Args:
            fens: List of FEN strings

        Returns:
            Tensor of shape (batch_size, 15, 8, 8)
        """
        return torch.stack([self.fen_to_tensor(fen) for fen in fens])
