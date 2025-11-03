"""
Optimized inference engine for chess evaluation.

Features:
- Position caching with LRU eviction
- Batch processing
- Fast evaluation for real-time play
"""

import torch
import chess
from typing import List, Tuple, Optional, Dict
from functools import lru_cache
from pathlib import Path

from ...data.feature_extractor import ChessFeatureExtractor


class ChessInferenceEngine:
    """
    Optimized inference engine for real-time chess evaluation.

    Features:
    - Position caching with LRU eviction
    - Batch processing for multiple positions
    - Transposition table for equivalent positions
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        model: Optional[torch.nn.Module] = None,
        config: Optional[Dict] = None
    ):
        """
        Initialize inference engine.

        Args:
            model_path: Path to saved model checkpoint
            model: Pre-loaded model (alternative to model_path)
            config: Configuration dictionary
        """
        self.config = config or {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load or use provided model
        if model is not None:
            self.model = model
        elif model_path is not None:
            self.model = self.load_model(model_path)
        else:
            raise ValueError("Either model_path or model must be provided")

        self.model.to(self.device)
        self.model.eval()

        # Feature extractor
        self.feature_extractor = ChessFeatureExtractor()

        # Caching
        self.cache_size = self.config.get('cache_size', 10000)
        self._setup_cache()

    def _setup_cache(self):
        """Setup LRU cache for positions."""
        # We'll use a simple dictionary for now
        # In production, could use Redis or similar
        self.position_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def load_model(self, model_path: str) -> torch.nn.Module:
        """
        Load model from checkpoint.

        Args:
            model_path: Path to checkpoint file

        Returns:
            Loaded model
        """
        # PyTorch 2.6 defaults torch.load(weights_only=True), which breaks
        # loading our Trainer checkpoints that include optimizer/scheduler state
        # and numpy scalars. Explicitly set weights_only=False for trusted files.
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

        # Import model class
        from ..models.cnn_evaluator import CNNChessEvaluator

        # Create model with config from checkpoint
        model_config = checkpoint.get('config', {})
        model = CNNChessEvaluator(model_config)

        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])

        return model

    def evaluate_position(
        self,
        fen: str,
        use_cache: bool = True
    ) -> float:
        """
        Evaluate a single chess position.

        First checks cache, then computes if needed.
        This hierarchical approach minimizes computation time.

        Args:
            fen: FEN string of position
            use_cache: Whether to use cache

        Returns:
            Evaluation in centipawns (positive = white advantage)
        """
        # Check cache first
        if use_cache and fen in self.position_cache:
            self.cache_hits += 1
            return self.position_cache[fen]

        self.cache_misses += 1

        # Convert FEN to tensor
        position_tensor = self.feature_extractor.fen_to_tensor(fen)
        position_tensor = position_tensor.unsqueeze(0).to(self.device)

        # Evaluate
        with torch.no_grad():
            evaluation = self.model(position_tensor).item()

        # Cache result
        if use_cache:
            # Simple cache eviction if too large
            if len(self.position_cache) >= self.cache_size:
                # Remove oldest entries (first 10%)
                items = list(self.position_cache.items())
                self.position_cache = dict(items[len(items) // 10:])

            self.position_cache[fen] = evaluation

        return evaluation

    def evaluate_batch(self, fens: List[str]) -> List[float]:
        """
        Efficiently evaluate multiple positions in batch.

        Batching amortizes the overhead of model invocation,
        like cooking multiple dishes in the same oven.

        Args:
            fens: List of FEN strings

        Returns:
            List of evaluations in centipawns
        """
        # Separate cached and uncached
        cached_evals = {}
        uncached_fens = []
        uncached_indices = []

        for i, fen in enumerate(fens):
            if fen in self.position_cache:
                cached_evals[i] = self.position_cache[fen]
                self.cache_hits += 1
            else:
                uncached_fens.append(fen)
                uncached_indices.append(i)
                self.cache_misses += 1

        # Evaluate uncached positions in batch
        if uncached_fens:
            tensors = [self.feature_extractor.fen_to_tensor(fen) for fen in uncached_fens]
            batch_tensor = torch.stack(tensors).to(self.device)

            with torch.no_grad():
                evaluations = self.model(batch_tensor).squeeze().cpu().numpy()

            # Handle single element case
            if len(uncached_fens) == 1:
                evaluations = [float(evaluations)]
            else:
                evaluations = evaluations.tolist()

            # Cache new evaluations
            for fen, eval_val in zip(uncached_fens, evaluations):
                self.position_cache[fen] = eval_val

        # Combine results in original order
        results = [0.0] * len(fens)
        for i, eval_val in cached_evals.items():
            results[i] = eval_val
        for i, eval_val in zip(uncached_indices, evaluations):
            results[i] = eval_val

        return results

    def suggest_best_move(
        self,
        board: chess.Board,
        top_k: int = 3
    ) -> List[Tuple[chess.Move, float]]:
        """
        Suggest best moves without full tree search.

        Uses evaluation of resulting positions to rank moves.

        Args:
            board: Current board position
            top_k: Number of top moves to return

        Returns:
            List of (move, evaluation) tuples, sorted best to worst
        """
        # Get all legal moves
        legal_moves = list(board.legal_moves)

        if not legal_moves:
            return []

        # Batch evaluate all resulting positions
        positions_to_eval = []
        for move in legal_moves:
            board.push(move)
            positions_to_eval.append(board.fen())
            board.pop()

        evaluations = self.evaluate_batch(positions_to_eval)

        # Adjust sign based on whose turn it is
        # After a move, it's the opponent's turn, so negate
        if board.turn == chess.WHITE:
            # We made a move for white, now it's black's turn
            # More negative eval = better for white (bad for black)
            evaluations = [-e for e in evaluations]
        else:
            # We made a move for black, now it's white's turn
            # More positive eval = better for black (bad for white)
            pass  # Keep as is

        # Sort by evaluation (higher = better for current player)
        move_evals = list(zip(legal_moves, evaluations))
        move_evals.sort(key=lambda x: x[1], reverse=True)

        return move_evals[:top_k]

    def get_cache_stats(self) -> Dict[str, any]:
        """
        Get cache performance statistics.

        Returns:
            Dictionary with cache statistics
        """
        total = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total if total > 0 else 0

        return {
            'cache_size': len(self.position_cache),
            'max_cache_size': self.cache_size,
            'hits': self.cache_hits,
            'misses': self.cache_misses,
            'hit_rate': hit_rate
        }

    def clear_cache(self):
        """Clear the position cache."""
        self.position_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0
