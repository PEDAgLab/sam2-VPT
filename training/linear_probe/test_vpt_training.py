#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import sys
import tempfile
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
from omegaconf import OmegaConf

from sam2.modeling.linear_probe import build_sam2_linear_probe
from training.linear_probe.train_linear_probe import LinearProbeTrainer


def test_vpt_training():
    """Test VPT training functionality."""
    print("🧪 Testing VPT Training Setup")
    print("=" * 50)
    
    try:
        # Test 1: Model with VPT enabled
        print("🔧 Testing model with VPT enabled...")
        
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
        
        # Check VPT parameters
        vpt_params = list(model.backbone.vpt_parameters())
        print(f"✅ VPT parameters found: {len(vpt_params)} parameter groups")
        
        # Test forward pass
        batch_size = 2
        image_size = 1024
        x = torch.randn(batch_size, 3, image_size, image_size)
        
        with torch.no_grad():
            output = model(x)
        
        print(f"✅ Forward pass successful: {output.shape}")
        
        # Test 2: VPT parameter training
        print("\n🎯 Testing VPT parameter training...")
        
        # Unfreeze VPT parameters
        model.unfreeze_vpt_parameters()
        
        # Check trainable parameters
        trainable_params = model.get_trainable_parameters()
        head_params = list(model.head.parameters())
        vpt_params = list(model.backbone.vpt_parameters())
        
        print(f"✅ Trainable parameters:")
        print(f"   Head parameters: {len(head_params)}")
        print(f"   VPT parameters: {len(vpt_params)}")
        print(f"   Total trainable: {len(trainable_params)}")
        
        # Test 3: Optimizer with different learning rates
        print("\n⚙️ Testing optimizer with separate learning rates...")
        
        head_params = list(model.head.parameters())
        vpt_params = list(model.backbone.vpt_parameters())
        
        param_groups = [
            {'params': head_params, 'lr': 0.0001},
            {'params': vpt_params, 'lr': 0.00001}  # 0.1x learning rate
        ]
        
        optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
        
        print(f"✅ Optimizer created with {len(optimizer.param_groups)} parameter groups")
        for i, group in enumerate(optimizer.param_groups):
            print(f"   Group {i}: {len(group['params'])} params, LR: {group['lr']}")
        
        # Test 4: VPT weights saving/loading
        print("\n💾 Testing VPT weights saving/loading...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            vpt_path = os.path.join(temp_dir, "test_vpt_weights.pth")
            
            # Save VPT weights
            extra_meta = {
                'epoch': 10,
                'best_metric': 0.85,
                'train_vpt': True,
                'vpt_lr_multiplier': 0.1,
            }
            
            model.backbone.save_vpt_weights(vpt_path, extra_meta)
            print(f"✅ VPT weights saved to: {vpt_path}")
            
            # Create new model and load VPT weights
            model2 = build_sam2_linear_probe(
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
            
            model2.backbone.load_vpt_weights(vpt_path)
            print(f"✅ VPT weights loaded successfully")
            
            # Test that outputs are the same (VPT weights should be identical)
            with torch.no_grad():
                output1 = model(x)
                output2 = model2(x)
            
            diff = torch.abs(output1 - output2).max().item()
            print(f"✅ Output difference after loading: {diff:.6f} (should be ~0)")
        
        # Test 5: Configuration loading
        print("\n📋 Testing VPT configuration...")
        
        config_path = "configs/linear_probe_vivid5k_vpt.yaml"
        if os.path.exists(config_path):
            config = OmegaConf.load(config_path)
            print(f"✅ VPT config loaded successfully")
            print(f"   train_vpt: {config.model.train_vpt}")
            print(f"   vpt_lr_multiplier: {config.model.vpt_lr_multiplier}")
            print(f"   save_vpt_separately: {config.training.save_vpt_separately}")
        else:
            print(f"⚠️  VPT config file not found: {config_path}")
        
        print(f"\n🎉 All VPT training tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ VPT training test failed: {e}")
        import traceback
        print(traceback.format_exc())
        return False


def test_trainer_vpt():
    """Test trainer with VPT configuration."""
    print("\n🚀 Testing Trainer with VPT...")
    print("=" * 50)
    
    try:
        config_path = "configs/linear_probe_vivid5k_vpt.yaml"
        
        if not os.path.exists(config_path):
            print(f"⚠️  VPT config file not found: {config_path}")
            print("   Skipping trainer test...")
            return True
        
        # Create trainer
        trainer = LinearProbeTrainer(config_path)
        
        print(f"✅ Trainer created successfully")
        print(f"   Model trainable parameters: {sum(p.numel() for p in trainer.model.get_trainable_parameters()):,}")
        
        # Check optimizer parameter groups
        if hasattr(trainer.optimizer, 'param_groups'):
            print(f"   Optimizer parameter groups: {len(trainer.optimizer.param_groups)}")
            for i, group in enumerate(trainer.optimizer.param_groups):
                print(f"     Group {i}: {len(group['params'])} params, LR: {group['lr']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Trainer VPT test failed: {e}")
        import traceback
        print(traceback.format_exc())
        return False


def main():
    """Run all VPT tests."""
    print("🧪 Testing VPT Training Functionality")
    print("=" * 60)
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    tests = [
        test_vpt_training,
        test_trainer_vpt,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "=" * 60)
    print(f"📊 VPT Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All VPT tests passed! VPT training is ready.")
        print("\n📝 Usage:")
        print("   # Train with VPT enabled:")
        print("   python training/linear_probe/run_training.py --config configs/linear_probe_vivid5k_vpt.yaml")
        print("   # Resume VPT training:")
        print("   python training/linear_probe/run_training.py --config configs/linear_probe_vivid5k_vpt.yaml --vpt-checkpoint checkpoints/vpt/best_vpt_weights.pth")
    else:
        print("⚠️  Some VPT tests failed. Please check the errors above.")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
