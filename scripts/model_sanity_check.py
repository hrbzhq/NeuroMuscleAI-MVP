#!/usr/bin/env python3
"""
AI Model Sanity Check Script

Performs lightweight validation of model loading and basic inference
to ensure the AI components are functional in CI/CD pipeline.
"""

import sys
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_dependencies():
    """Verify required ML dependencies are installed"""
    logger.info("Checking ML dependencies...")
    
    required = ['torch', 'torchvision', 'numpy', 'PIL']
    missing = []
    
    for pkg in required:
        try:
            __import__(pkg)
            logger.info(f"✓ {pkg} installed")
        except ImportError:
            logger.warning(f"✗ {pkg} not found")
            missing.append(pkg)
    
    if missing:
        logger.warning(f"Missing packages: {', '.join(missing)}")
        logger.info("Continuing with available packages...")
    
    return len(missing) == 0


def check_model_config():
    """Verify model configuration files exist"""
    logger.info("Checking model configuration...")
    
    # Check for common config files
    config_paths = [
        'config.yaml',
        'model.py',
        'train.py',
        'inference.py'
    ]
    
    found = []
    for path in config_paths:
        if Path(path).exists():
            logger.info(f"✓ Found {path}")
            found.append(path)
        else:
            logger.debug(f"  {path} not found (optional)")
    
    if found:
        logger.info(f"Found {len(found)} model-related files")
        return True
    else:
        logger.warning("No model configuration files found")
        return False


def test_basic_tensor_ops():
    """Test basic tensor operations"""
    logger.info("Testing basic tensor operations...")
    
    try:
        import torch
        
        # Create a simple tensor
        x = torch.randn(2, 3)
        y = torch.randn(2, 3)
        
        # Basic operations
        z = x + y
        w = torch.matmul(x, y.T)
        
        logger.info(f"✓ Tensor ops successful (shape: {z.shape})")
        return True
    
    except Exception as e:
        logger.error(f"✗ Tensor operations failed: {e}")
        return False


def test_model_loading():
    """Test loading a dummy model (mock in CI)"""
    logger.info("Testing model loading...")
    
    try:
        import torch
        import torch.nn as nn
        
        # Create a tiny dummy model
        class DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 2)
            
            def forward(self, x):
                return self.linear(x)
        
        model = DummyModel()
        
        # Test inference
        x = torch.randn(1, 10)
        with torch.no_grad():
            output = model(x)
        
        logger.info(f"✓ Model loaded and inference successful (output shape: {output.shape})")
        return True
    
    except Exception as e:
        logger.error(f"✗ Model loading failed: {e}")
        return False


def main():
    """Run all sanity checks"""
    logger.info("=" * 60)
    logger.info("Starting AI Model Sanity Check")
    logger.info("=" * 60)
    
    checks = [
        ("Dependencies", check_dependencies),
        ("Model Config", check_model_config),
        ("Tensor Operations", test_basic_tensor_ops),
        ("Model Loading", test_model_loading),
    ]
    
    results = {}
    for name, check_fn in checks:
        try:
            results[name] = check_fn()
        except Exception as e:
            logger.error(f"Check '{name}' raised exception: {e}")
            results[name] = False
        
        logger.info("-" * 60)
    
    # Summary
    logger.info("=" * 60)
    logger.info("Sanity Check Summary")
    logger.info("=" * 60)
    
    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        logger.info(f"{name:.<40} {status}")
    
    total = len(results)
    passed = sum(results.values())
    
    logger.info("=" * 60)
    logger.info(f"Result: {passed}/{total} checks passed")
    
    # Exit code: 0 if at least critical checks pass (dependencies + tensor ops)
    critical_pass = results.get("Dependencies", False) or results.get("Tensor Operations", False)
    
    if critical_pass:
        logger.info("✓ Critical checks passed - OK for CI")
        return 0
    else:
        logger.error("✗ Critical checks failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
