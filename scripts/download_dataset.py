#!/usr/bin/env python3
"""
Download chess dataset from Kaggle or create sample dataset.

Usage:
    python scripts/download_dataset.py
"""

import argparse
import os
import pandas as pd
import chess
import random
from pathlib import Path
import sys


def create_sample_dataset(output_path: str, num_samples: int = 1000):
    """
    Create a small sample dataset for testing.

    This generates random positions and uses a simple evaluation function.
    For production, use a real dataset from Kaggle or Lichess.
    """
    print(f"Creating sample dataset with {num_samples} positions...")

    data = []

    # Piece values for simple evaluation
    PIECE_VALUES = {
        chess.PAWN: 100,
        chess.KNIGHT: 320,
        chess.BISHOP: 330,
        chess.ROOK: 500,
        chess.QUEEN: 900,
        chess.KING: 0
    }

    for i in range(num_samples):
        # Start from standard position
        board = chess.Board()

        # Make random moves to create positions
        num_moves = random.randint(5, 40)
        for _ in range(num_moves):
            if board.is_game_over():
                break

            legal_moves = list(board.legal_moves)
            if not legal_moves:
                break

            move = random.choice(legal_moves)
            board.push(move)

        # Calculate simple evaluation
        if board.is_game_over():
            outcome = board.outcome()
            if outcome and outcome.winner == chess.WHITE:
                evaluation = 10000
            elif outcome and outcome.winner == chess.BLACK:
                evaluation = -10000
            else:
                evaluation = 0
        else:
            # Material count
            evaluation = 0
            for square, piece in board.piece_map().items():
                value = PIECE_VALUES[piece.piece_type]
                if piece.color == chess.WHITE:
                    evaluation += value
                else:
                    evaluation -= value

        data.append({
            'FEN': board.fen(),
            'Evaluation': evaluation
        })

        if (i + 1) % 100 == 0:
            print(f"  Generated {i + 1}/{num_samples} positions...")

    # Create DataFrame and save
    df = pd.DataFrame(data)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"\nDataset saved to: {output_path}")
    print(f"Total positions: {len(df)}")
    print(f"Evaluation range: [{df['Evaluation'].min()}, {df['Evaluation'].max()}]")

    return df


def _ensure_kaggle_config_from_project_root():
    """
    If a project-local .kaggle/kaggle.json exists, point Kaggle SDK to it.

    This allows keeping credentials inside the project directory while
    remaining git-ignored. Users can also rely on the default
    %USERPROFILE%/.kaggle/kaggle.json location.
    """
    project_root = Path(__file__).parent.parent
    project_kaggle_dir = project_root / '.kaggle'
    project_kaggle_json = project_kaggle_dir / 'kaggle.json'

    if project_kaggle_json.exists():
        # Respect an existing explicit setting, otherwise set it
        os.environ.setdefault('KAGGLE_CONFIG_DIR', str(project_kaggle_dir))


def download_kaggle_dataset(dataset_name: str, output_dir: str):
    """
    Download dataset from Kaggle.

    Requires kaggle API credentials to be configured.
    """
    # Prefer project-local credentials if present
    _ensure_kaggle_config_from_project_root()

    try:
        import kaggle
    except ImportError:
        print("Error: kaggle package not installed")
        print("Install it with: pip install kaggle")
        return None

    print(f"Downloading {dataset_name} from Kaggle...")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    try:
        kaggle.api.dataset_download_files(
            dataset_name,
            path=output_dir,
            unzip=True
        )
        print(f"Dataset downloaded to: {output_dir}")
        return True
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nTo use Kaggle API:")
        print("  1. Create account at https://www.kaggle.com")
        print("  2. Get API token from https://www.kaggle.com/settings")
        print("  3. Place kaggle.json in ~/.kaggle/")
        return False


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Download or create chess dataset')

    parser.add_argument(
        '--kaggle-dataset',
        type=str,
        default=None,
        help='Kaggle dataset name (e.g., "ronakbadhe/chess-evaluations")'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data',
        help='Output directory for dataset'
    )
    parser.add_argument(
        '--sample-size',
        type=int,
        default=5000,
        help='Number of samples to generate if creating sample dataset'
    )
    parser.add_argument(
        '--create-sample',
        action='store_true',
        help='Create sample dataset instead of downloading'
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Chess Dataset Setup")
    print("=" * 60)

    if args.create_sample or args.kaggle_dataset is None:
        # Create sample dataset
        output_file = Path(args.output_dir) / 'chess_evaluations.csv'
        create_sample_dataset(str(output_file), args.sample_size)
    else:
        # Try to download from Kaggle
        success = download_kaggle_dataset(args.kaggle_dataset, args.output_dir)
        if not success:
            print("\nFalling back to creating sample dataset...")
            output_file = Path(args.output_dir) / 'chess_evaluations.csv'
            create_sample_dataset(str(output_file), args.sample_size)

    print("\nDataset ready! You can now train the model with:")
    print(f"  python scripts/train_model.py --data-path {args.output_dir}/chess_evaluations.csv")


if __name__ == '__main__':
    main()
