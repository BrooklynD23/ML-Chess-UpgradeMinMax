#!/usr/bin/env python3
"""
Automated setup and run script for Chess ML Engine.

This script automates the entire workflow:
1. Creates/activates virtual environment
2. Installs requirements
3. Downloads dataset from Kaggle (or creates sample)
4. Trains the model
5. Launches the GUI application

Usage:
    python scripts/setup_and_run.py [--skip-training] [--skip-download] [--use-sample]
"""

import argparse
import sys
import subprocess
import platform
import shutil
from pathlib import Path


# Project root (scripts/ -> project root)
BASE_DIR = Path(__file__).resolve().parents[1]


def print_header(text):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60 + "\n")


def print_step(step_num, total, text):
    """Print a step indicator."""
    print(f"\n[{step_num}/{total}] {text}")
    print("-" * 60)


def run_command(cmd, check=True, shell=None, cwd=None):
    """Run a shell command and return success status."""
    if shell is None:
        shell = platform.system() == "Windows"
    if cwd is None:
        cwd = BASE_DIR

    if isinstance(cmd, list):
        cmd = [str(part) for part in cmd]
    else:
        cmd = str(cmd)
    
    try:
        result = subprocess.run(
            cmd,
            shell=shell,
            check=check,
            capture_output=False,
            text=True,
            cwd=str(cwd) if cwd is not None else None
        )
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {e}")
        return False
    except FileNotFoundError:
        print(f"Command not found: {cmd[0] if isinstance(cmd, list) else cmd}")
        return False


def get_python_cmd():
    """Get the Python command to use."""
    if platform.system() == "Windows":
        # On Windows, prefer python over python3
        for cmd in ["python", "python3", "py"]:
            try:
                subprocess.run([cmd, "--version"], capture_output=True, check=True)
                return cmd
            except (subprocess.CalledProcessError, FileNotFoundError):
                continue
    else:
        # On Unix-like systems, prefer python3
        for cmd in ["python3", "python"]:
            try:
                subprocess.run([cmd, "--version"], capture_output=True, check=True)
                return cmd
            except (subprocess.CalledProcessError, FileNotFoundError):
                continue
    
    raise RuntimeError("Python not found! Please install Python 3.8 or higher.")


def setup_venv(python_cmd):
    """Create virtual environment if it doesn't exist."""
    venv_path = BASE_DIR / "venv"

    if venv_path.exists():
        venv_python = get_venv_python()
        if venv_python.exists():
            try:
                subprocess.run([str(venv_python), "--version"], capture_output=True, check=True)
                print("✓ Virtual environment already exists")
                return True
            except (subprocess.CalledProcessError, FileNotFoundError):
                print("⚠ Existing virtual environment is corrupted. Recreating...")
        else:
            print("⚠ Existing virtual environment is missing its Python executable. Recreating...")

        try:
            shutil.rmtree(venv_path)
        except Exception as exc:
            print(f"✗ Failed to remove existing virtual environment: {exc}")
            return False

    print("Creating virtual environment...")
    if not run_command([python_cmd, "-m", "venv", str(venv_path)], cwd=BASE_DIR):
        print("✗ Failed to create virtual environment")
        return False
    
    print("✓ Virtual environment created")
    return True


def get_venv_python():
    """Get the path to the venv Python executable."""
    venv_path = BASE_DIR / "venv"
    if platform.system() == "Windows":
        return venv_path / "Scripts" / "python.exe"
    else:
        return venv_path / "bin" / "python"


def install_requirements(python_cmd):
    """Install requirements from requirements.txt."""
    requirements_path = BASE_DIR / "requirements.txt"

    if not requirements_path.exists():
        print("✗ requirements.txt not found!")
        return False
    
    print("Installing requirements...")
    if not run_command([python_cmd, "-m", "pip", "install", "--upgrade", "pip", "--quiet"]):
        print("Warning: Failed to upgrade pip, continuing anyway...")
    
    if not run_command([python_cmd, "-m", "pip", "install", "-r", str(requirements_path)]):
        print("✗ Failed to install requirements")
        return False
    
    print("✓ Requirements installed")
    return True


def download_dataset(python_cmd, use_sample=False):
    """Download dataset from Kaggle or create sample."""
    data_dir = BASE_DIR / "data"
    data_file = data_dir / "chess_evaluations.csv"
    dataset_script = BASE_DIR / "scripts" / "download_dataset.py"
    
    if data_file.exists():
        print(f"✓ Dataset already exists at {data_file}")
        return True
    
    if use_sample:
        print("Creating sample dataset...")
        if run_command([
            python_cmd,
            str(dataset_script),
            "--create-sample",
            "--sample-size", "10000",
            "--output-dir", str(data_dir)
        ]):
            print("✓ Sample dataset created")
            return True
        else:
            print("✗ Failed to create sample dataset")
            return False
    
    # Try to download from Kaggle
    print("Attempting to download dataset from Kaggle...")
    if run_command([
        python_cmd,
        str(dataset_script),
        "--kaggle-dataset", "ronakbadhe/chess-evaluations",
        "--output-dir", str(data_dir)
    ]):
        if data_file.exists():
            print("✓ Dataset downloaded from Kaggle")
            return True
    
    # Fallback to sample dataset
    print("\nKaggle download failed or dataset not found.")
    print("Falling back to creating sample dataset...")
    if run_command([
        python_cmd,
        str(dataset_script),
        "--create-sample",
        "--sample-size", "10000",
        "--output-dir", str(data_dir)
    ]):
        print("✓ Sample dataset created")
        return True
    
    print("✗ Failed to create dataset")
    return False


def train_model(python_cmd, epochs=50, batch_size=64, learning_rate=0.001):
    """Train the ML model."""
    model_path = BASE_DIR / "models" / "production" / "chess_evaluator.pt"
    train_script = BASE_DIR / "scripts" / "train_model.py"
    
    if model_path.exists():
        print(f"✓ Trained model already exists at {model_path}")
        response = input("  Retrain? (y/N): ").strip().lower()
        if response != 'y':
            print("  Skipping training, using existing model")
            return True
    
    data_file = BASE_DIR / "data" / "chess_evaluations.csv"
    if not data_file.exists():
        print("✗ Dataset not found! Please download it first.")
        return False
    
    print("Training model (this may take a while)...")
    print(f"  Epochs: {epochs}, Batch size: {batch_size}, Learning rate: {learning_rate}")
    
    if run_command([
        python_cmd,
        str(train_script),
        "--data-path", str(data_file),
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--learning-rate", str(learning_rate)
    ]):
        if model_path.exists():
            print("✓ Model training completed")
            return True
        else:
            print("✗ Training completed but model file not found")
            return False
    else:
        print("✗ Model training failed")
        return False


def run_gui(python_cmd):
    """Launch the GUI application."""
    gui_file = BASE_DIR / "chess_app_standalone.py"
    
    if not gui_file.exists():
        print("✗ chess_app_standalone.py not found!")
        return False
    
    print("\n" + "=" * 60)
    print("  Launching Chess ML Engine GUI...")
    print("=" * 60 + "\n")
    
    # Run the GUI (this will block until GUI is closed)
    run_command([python_cmd, str(gui_file)], check=False)
    return True


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Automated setup and run script for Chess ML Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full setup and run
  python scripts/setup_and_run.py
  
  # Skip training (use existing model)
  python scripts/setup_and_run.py --skip-training
  
  # Use sample dataset instead of Kaggle
  python scripts/setup_and_run.py --use-sample
  
  # Skip dataset download (use existing)
  python scripts/setup_and_run.py --skip-download
        """
    )
    
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip model training (use existing model if available)"
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip dataset download (use existing dataset if available)"
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Create sample dataset instead of downloading from Kaggle"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for training (default: 64)"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Learning rate for training (default: 0.001)"
    )
    
    args = parser.parse_args()
    
    print_header("Chess ML Engine - Automated Setup")
    
    # Get Python command
    try:
        python_cmd = get_python_cmd()
        print(f"Using Python: {python_cmd}")
    except RuntimeError as e:
        print(f"✗ {e}")
        sys.exit(1)
    
    # Step 1: Setup virtual environment
    print_step(1, 5, "Setting up virtual environment")
    if not setup_venv(python_cmd):
        print("✗ Failed to setup virtual environment")
        sys.exit(1)
    
    # Get venv Python
    venv_python = get_venv_python()
    if not venv_python.exists():
        print("✗ Virtual environment Python not found!")
        sys.exit(1)
    
    # Step 2: Install requirements
    print_step(2, 5, "Installing requirements")
    if not install_requirements(str(venv_python)):
        print("✗ Failed to install requirements")
        sys.exit(1)
    
    # Step 3: Download dataset
    if not args.skip_download:
        print_step(3, 5, "Setting up dataset")
        if not download_dataset(str(venv_python), use_sample=args.use_sample):
            print("✗ Failed to setup dataset")
            sys.exit(1)
    else:
        print_step(3, 5, "Skipping dataset download")
        data_file = BASE_DIR / "data" / "chess_evaluations.csv"
        if not data_file.exists():
            print("✗ Dataset not found! Remove --skip-download to download it.")
            sys.exit(1)
        print("✓ Using existing dataset")
    
    # Step 4: Train model
    if not args.skip_training:
        print_step(4, 5, "Training model")
        if not train_model(
            str(venv_python),
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate
        ):
            print("✗ Failed to train model")
            print("  You can still run the GUI, but it will use heuristic evaluation")
            response = input("  Continue anyway? (y/N): ").strip().lower()
            if response != 'y':
                sys.exit(1)
    else:
        print_step(4, 5, "Skipping model training")
        model_path = BASE_DIR / "models" / "production" / "chess_evaluator.pt"
        if not model_path.exists():
            print("⚠ No trained model found. GUI will use heuristic evaluation.")
        else:
            print("✓ Using existing model")
    
    # Step 5: Run GUI
    print_step(5, 5, "Launching GUI")
    run_gui(str(venv_python))
    
    print_header("Setup complete! Enjoy playing chess!")


if __name__ == "__main__":
    main()
