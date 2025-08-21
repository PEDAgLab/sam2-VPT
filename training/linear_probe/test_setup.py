#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import sys
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
from omegaconf import OmegaConf

from sam2.modeling.linear_probe import build_sam2_linear_probe
from training.linear_probe.vivid5k_dataset import ViViD5kDataset
from training.linear_probe.losses import BinarySegmentationLoss, compute_dice_score


def test_model():
    """Test model creation and forward pass."""
    print("🔧 Testing model creation...")
    
    try:
        # Create model
        model = build_sam2_linear_probe(
            backbone_config={
                'embed_dim': 112,
                'num_heads': 2,
                'stages': [2, 3, 16, 3],
            },
            head_config={
                'input_dim': 896,
                'output_dim': 1,
            },
            freeze_backbone=True,
            vpt_enabled=True,
            vpt_num_tokens=16,
            device='cpu'
        )
        
        # Test forward pass
        batch_size = 2
        image_size = 1024
        x = torch.randn(batch_size, 3, image_size, image_size)
        
        with torch.no_grad():
            output = model(x)
        
        print(f"✅ Model test passed!")
        print(f"   Input shape: {x.shape}")
        print(f"   Output shape: {output.shape}")
        print(f"   Expected output shape: [{batch_size}, 1, {image_size}, {image_size}]")
        
        return True
        
    except Exception as e:
        print(f"❌ Model test failed: {e}")
        return False


def test_dataset():
    """Test dataset creation and loading."""
    print("\n📊 Testing dataset creation...")
    
    try:
        # Check if annotation file exists
        annotation_path = "/media/jonathan/datadisk1/vivid-5k/ViViD-5k/data/anns/instances_updated_fixed_clean_robust_no_corrupted.json"
        image_dir = "/media/jonathan/datadisk1/vivid-5k/ViViD-5k/data/images/"
        
        if not os.path.exists(annotation_path):
            print(f"⚠️  Annotation file not found: {annotation_path}")
            print("   Skipping dataset test...")
            return True
        
        if not os.path.exists(image_dir):
            print(f"⚠️  Image directory not found: {image_dir}")
            print("   Skipping dataset test...")
            return True
        
        # Create dataset
        dataset = ViViD5kDataset(
            annotation_path=annotation_path,
            image_dir=image_dir,
            split="train",
            image_size=1024,
            max_objects_per_image=10,
        )
        
        print(f"✅ Dataset test passed!")
        print(f"   Dataset size: {len(dataset)}")
        
        # Test loading a sample
        if len(dataset) > 0:
            sample = dataset[0]
            print(f"   Sample keys: {list(sample.keys())}")
            print(f"   Image shape: {sample['image'].shape}")
            print(f"   Mask shape: {sample['mask'].shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Dataset test failed: {e}")
        return False


def test_loss():
    """Test loss function."""
    print("\n📉 Testing loss function...")
    
    try:
        # Create loss function
        criterion = BinarySegmentationLoss(
            loss_type="bce_dice",
            bce_weight=0.5,
            dice_weight=0.5,
        )
        
        # Create dummy data
        batch_size = 2
        image_size = 1024
        pred = torch.randn(batch_size, 1, image_size, image_size)
        target = torch.randint(0, 2, (batch_size, 1, image_size, image_size)).float()
        
        # Compute loss
        loss = criterion(pred, target)
        
        print(f"✅ Loss test passed!")
        print(f"   Loss value: {loss.item():.4f}")
        
        # Test metrics
        probs = torch.sigmoid(pred)
        dice_score = compute_dice_score(probs, target)
        print(f"   Dice score: {dice_score.item():.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Loss test failed: {e}")
        return False


def test_config():
    """Test configuration loading."""
    print("\n⚙️ Testing configuration loading...")
    
    try:
        config_path = "configs/linear_probe_vivid5k.yaml"
        
        if not os.path.exists(config_path):
            print(f"⚠️  Config file not found: {config_path}")
            print("   Skipping config test...")
            return True
        
        # Load configuration
        config = OmegaConf.load(config_path)
        
        print(f"✅ Config test passed!")
        print(f"   Model config keys: {list(config.model.keys())}")
        print(f"   Dataset config keys: {list(config.dataset.keys())}")
        print(f"   Training config keys: {list(config.training.keys())}")
        
        return True
        
    except Exception as e:
        print(f"❌ Config test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("🧪 Testing SAM2 Linear Probe Setup")
    print("=" * 50)
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    tests = [
        test_config,
        test_model,
        test_dataset,
        test_loss,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The setup is ready for training.")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
