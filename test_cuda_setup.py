    #!/usr/bin/env python3
"""
Test script to verify CUDA GPU setup for Chess ML Engine.

Run this to check if your CUDA environment is properly configured.
"""

import sys
import torch
from pathlib import Path

def print_header(text):
    """Print formatted header."""
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)

def test_pytorch():
    """Test PyTorch installation and CUDA availability."""
    print_header("PyTorch and CUDA Information")
    
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"\nCUDA version (compiled): {torch.version.cuda}")
        print(f"cuDNN version: {torch.backends.cudnn.version()}")
        print(f"GPU count: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Compute Capability: {torch.cuda.get_device_capability(i)}")
            print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
        
        print("\n✅ CUDA is available and ready to use!")
        return True
    else:
        print("\n⚠️  CUDA is not available. PyTorch will use CPU.")
        print("\nTroubleshooting:")
        print("1. Check if you installed PyTorch with CUDA support")
        print("2. Verify NVIDIA drivers are installed: nvidia-smi")
        print("3. Reinstall PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cu118")
        return False

def test_tensor_operations():
    """Test basic tensor operations on GPU."""
    print_header("Testing GPU Tensor Operations")
    
    if not torch.cuda.is_available():
        print("Skipping GPU tests (CUDA not available)")
        return False
    
    try:
        # Create test tensors
        a = torch.randn(1000, 1000).cuda()
        b = torch.randn(1000, 1000).cuda()
        
        print("Created two 1000x1000 tensors on GPU")
        print(f"Tensor device: {a.device}")
        
        # Perform matrix multiplication
        import time
        start = time.time()
        c = torch.matmul(a, b)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        
        print(f"Matrix multiplication completed in {elapsed:.4f} seconds")
        print(f"Result shape: {c.shape}")
        print(f"Result device: {c.device}")
        
        print("\n✅ GPU tensor operations working correctly!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error during GPU operations: {e}")
        return False

def test_model_inference():
    """Test loading and running a model on GPU."""
    print_header("Testing Model Inference on GPU")
    
    if not torch.cuda.is_available():
        print("Skipping model inference tests (CUDA not available)")
        return False
    
    try:
        # Import model
        from src.ml.models.cnn_evaluator import CNNChessEvaluator
        from src.data.feature_extractor import ChessFeatureExtractor
        
        # Create model
        model = CNNChessEvaluator()
        model = model.cuda()
        model.eval()
        
        print(f"Model created with {model.count_parameters():,} parameters")
        print(f"Model moved to: {next(model.parameters()).device}")
        
        # Create sample input
        feature_extractor = ChessFeatureExtractor()
        sample_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        
        position_tensor = feature_extractor.fen_to_tensor(sample_fen)
        position_tensor = position_tensor.unsqueeze(0).cuda()
        
        print(f"Sample position tensor shape: {position_tensor.shape}")
        print(f"Sample position tensor device: {position_tensor.device}")
        
        # Run inference
        with torch.no_grad():
            evaluation = model(position_tensor)
        
        print(f"Evaluation result: {evaluation.item():.2f} centipawns")
        print(f"Output device: {evaluation.device}")
        
        print("\n✅ Model inference on GPU working correctly!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error during model inference: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_memory_benchmark():
    """Benchmark GPU memory allocation."""
    print_header("GPU Memory Benchmark")
    
    if not torch.cuda.is_available():
        print("Skipping memory benchmark (CUDA not available)")
        return False
    
    try:
        # Get GPU memory info
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"Total GPU memory: {total_memory:.2f} GB")
        
        # Allocate test tensors
        import time
        start = time.time()
        
        batch_sizes = [1, 32, 64, 128]
        for bs in batch_sizes:
            try:
                # Create batch of position tensors (15 channels, 8x8)
                batch = torch.randn(bs, 15, 8, 8).cuda()
                
                allocated = torch.cuda.memory_allocated() / 1e6
                reserved = torch.cuda.memory_reserved() / 1e6
                
                print(f"  Batch size {bs:3d}: Allocated={allocated:6.1f} MB, Reserved={reserved:6.1f} MB")
                
                del batch
                torch.cuda.empty_cache()
                
            except RuntimeError as e:
                print(f"  Batch size {bs:3d}: FAILED - {str(e)[:60]}")
        
        elapsed = time.time() - start
        print(f"\nBenchmark completed in {elapsed:.2f} seconds")
        
        print("\n💡 Batch size recommendations:")
        if total_memory >= 12:
            print("   - 128-256 batch size for fast training")
        elif total_memory >= 8:
            print("   - 64-128 batch size for fast training")
        elif total_memory >= 6:
            print("   - 32-64 batch size for moderate training")
        else:
            print("   - 32 batch size for constrained training")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during memory benchmark: {e}")
        return False

def test_training_setup():
    """Test if training components work."""
    print_header("Testing Training Setup")
    
    try:
        # Import training components
        from src.ml.training.trainer import ChessModelTrainer
        from src.ml.models.cnn_evaluator import CNNChessEvaluator
        
        # Create model
        model = CNNChessEvaluator()
        
        # Create trainer config
        config = {
            'learning_rate': 0.001,
            'weight_decay': 0.01,
            'use_amp': torch.cuda.is_available(),
            'gradient_accumulation_steps': 1,
            'max_grad_norm': 1.0,
            'log_interval': 50,
            'patience': 10,
            'checkpoint_interval': 5
        }
        
        # Create trainer
        trainer = ChessModelTrainer(model, config)
        
        print(f"Trainer created successfully")
        print(f"Device: {trainer.device}")
        print(f"Mixed precision (AMP): {trainer.use_amp}")
        print(f"Optimizer: {type(trainer.optimizer).__name__}")
        print(f"Loss function: {type(trainer.criterion).__name__}")
        
        print("\n✅ Training setup ready!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error in training setup: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("=" * 60)
    print("  Chess ML Engine - CUDA Setup Verification")
    print("=" * 60)
    
    results = {}
    
    # Run tests
    results['pytorch'] = test_pytorch()
    results['tensor_ops'] = test_tensor_operations()
    results['model_inference'] = test_model_inference()
    results['memory'] = test_memory_benchmark()
    results['training'] = test_training_setup()
    
    # Summary
    print_header("Test Summary")
    
    total_tests = len(results)
    passed_tests = sum(results.values())
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {test_name:20s}: {status}")
    
    print(f"\nPassed: {passed_tests}/{total_tests} tests")
    
    if all(results.values()):
        print("\n" + "🎉" * 30)
        print("  All tests passed! Your CUDA environment is ready!")
        print("  You can now proceed with training the model.")
        print("🎉" * 30)
        return 0
    elif torch.cuda.is_available():
        print("\n⚠️  Some tests failed, but CUDA is available.")
        print("  GPU training should still work, but review errors above.")
        return 0
    else:
        print("\n❌ CUDA is not available. Please fix CUDA setup.")
        print("  See CUDA_SETUP_GUIDE.md for troubleshooting.")
        return 1

if __name__ == '__main__':
    sys.exit(main())
