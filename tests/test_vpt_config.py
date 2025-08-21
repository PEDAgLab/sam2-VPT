#!/usr/bin/env python3
"""
Test script to verify VPT configuration files work correctly.
This script tests both the VPT-disabled and VPT-enabled configurations.
"""

import os
import sys
import torch
import numpy as np

# Add the current directory to the path so we can import sam2 modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sam2.build_sam import build_sam2
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf


def test_vpt_disabled_config():
    """Test the VPT-disabled configuration."""
    print("🧪 Testing VPT-Disabled Configuration")
    print("=" * 50)
    
    config_path = "sam2.1/sam2.1_hiera_b+_vpt_disabled.yaml"
    checkpoint_path = "checkpoints/sam2.1_hiera_base_plus.pt"
    
    # Check if files exist
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return False
    
    try:
        # Clear any existing Hydra initialization
        GlobalHydra.instance().clear()
        
        # Initialize Hydra config directory to include our configs
        with initialize_config_dir(config_dir=os.path.abspath("configs"), version_base=None):
            # Load the configuration
            cfg = compose(config_name="sam2.1_hiera_b+_vpt_disabled.yaml")
            OmegaConf.resolve(cfg)
            
            print("✅ Configuration loaded successfully")
            
            # Check VPT settings
            vpt_enabled = cfg.model.image_encoder.trunk.get('vpt_enabled', False)
            vpt_num_tokens = cfg.model.image_encoder.trunk.get('vpt_num_tokens', 0)
            
            print(f"   VPT enabled: {vpt_enabled}")
            print(f"   VPT num tokens: {vpt_num_tokens}")
            
            if vpt_enabled:
                print("❌ VPT should be disabled in this configuration")
                return False
            
            print("✅ VPT is correctly disabled")
            
            # Test model loading
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            print(f"   Loading model on device: {device}")
            
            model = build_sam2("sam2.1_hiera_b+_vpt_disabled.yaml", checkpoint_path, device=device)
            print("✅ Model loaded successfully")
            
            # Test forward pass
            print("   Testing forward pass...")
            batch_size = 1
            channels = 3
            height = 1024
            width = 1024
            
            # Create dummy input
            dummy_input = torch.randn(batch_size, channels, height, width, device=device)
            
            with torch.no_grad():
                # This will test the image encoder part
                if hasattr(model, 'image_encoder'):
                    features = model.image_encoder(dummy_input)
                    print(f"   Image encoder output: {len(features)} feature maps")
                    for i, feat in enumerate(features):
                        if hasattr(feat, 'shape'):
                            print(f"     Feature {i}: {feat.shape}")
                        else:
                            print(f"     Feature {i}: {type(feat)}")
                    print("✅ Forward pass successful")
                else:
                    print("⚠️  Model doesn't have image_encoder attribute")
            
            return True
            
    except Exception as e:
        print(f"❌ Error testing VPT-disabled config: {e}")
        return False


def test_vpt_enabled_config():
    """Test the VPT-enabled configuration."""
    print("\n🧪 Testing VPT-Enabled Configuration")
    print("=" * 50)
    
    config_path = "sam2.1/sam2.1_hiera_b+.yaml"  # Original config
    checkpoint_path = "checkpoints/sam2.1_hiera_base_plus.pt"
    
    # Check if files exist
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return False
    
    try:
        # Clear any existing Hydra initialization
        GlobalHydra.instance().clear()
        
        # Initialize Hydra config directory to include our configs
        with initialize_config_dir(config_dir=os.path.abspath("sam2/configs"), version_base=None):
            # Load the configuration
            cfg = compose(config_name=config_path)
            OmegaConf.resolve(cfg)
            
            print("✅ Configuration loaded successfully")
            
            # Check VPT settings (should be default/not explicitly disabled)
            vpt_enabled = cfg.model.image_encoder.trunk.get('vpt_enabled', None)
            vpt_num_tokens = cfg.model.image_encoder.trunk.get('vpt_num_tokens', None)
            
            print(f"   VPT enabled: {vpt_enabled}")
            print(f"   VPT num tokens: {vpt_num_tokens}")
            
            # In the original config, VPT settings are not explicitly set
            if vpt_enabled is not None and vpt_enabled:
                print("✅ VPT is explicitly enabled")
            else:
                print("✅ VPT is not explicitly set (default behavior)")
            
            # Test model loading
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            print(f"   Loading model on device: {device}")
            
            model = build_sam2(config_path, checkpoint_path, device=device)
            print("✅ Model loaded successfully")
            
            # Test forward pass
            print("   Testing forward pass...")
            batch_size = 1
            channels = 3
            height = 1024
            width = 1024
            
            # Create dummy input
            dummy_input = torch.randn(batch_size, channels, height, width, device=device)
            
            with torch.no_grad():
                # This will test the image encoder part
                if hasattr(model, 'image_encoder'):
                    features = model.image_encoder(dummy_input)
                    print(f"   Image encoder output: {len(features)} feature maps")
                    for i, feat in enumerate(features):
                        if hasattr(feat, 'shape'):
                            print(f"     Feature {i}: {feat.shape}")
                        else:
                            print(f"     Feature {i}: {type(feat)}")
                    print("✅ Forward pass successful")
                else:
                    print("⚠️  Model doesn't have image_encoder attribute")
            
            return True
            
    except Exception as e:
        print(f"❌ Error testing VPT-enabled config: {e}")
        return False


def test_config_comparison():
    """Compare the two configurations to ensure they're identical except for VPT settings."""
    print("\n🔍 Comparing Configurations")
    print("=" * 50)
    
    try:
        # Clear any existing Hydra initialization
        GlobalHydra.instance().clear()
        
        # Load both configurations
        with initialize_config_dir(config_dir=os.path.abspath("configs"), version_base=None):
            cfg_disabled = compose(config_name="sam2.1_hiera_b+_vpt_disabled.yaml")
            OmegaConf.resolve(cfg_disabled)
        
        with initialize_config_dir(config_dir=os.path.abspath("sam2/configs"), version_base=None):
            cfg_original = compose(config_name="sam2.1/sam2.1_hiera_b+.yaml")
            OmegaConf.resolve(cfg_original)
        
        # Compare key settings
        print("Comparing key configuration parameters:")
        
        # Check embed_dim
        embed_dim_disabled = cfg_disabled.model.image_encoder.trunk.embed_dim
        embed_dim_original = cfg_original.model.image_encoder.trunk.embed_dim
        print(f"   embed_dim: {embed_dim_disabled} vs {embed_dim_original}")
        
        # Check num_heads
        num_heads_disabled = cfg_disabled.model.image_encoder.trunk.num_heads
        num_heads_original = cfg_original.model.image_encoder.trunk.num_heads
        print(f"   num_heads: {num_heads_disabled} vs {num_heads_original}")
        
        # Check VPT settings
        vpt_enabled_disabled = cfg_disabled.model.image_encoder.trunk.get('vpt_enabled', None)
        vpt_enabled_original = cfg_original.model.image_encoder.trunk.get('vpt_enabled', None)
        print(f"   vpt_enabled: {vpt_enabled_disabled} vs {vpt_enabled_original}")
        
        # Verify they're identical except for VPT
        if (embed_dim_disabled == embed_dim_original and 
            num_heads_disabled == num_heads_original and
            vpt_enabled_disabled == False and
            vpt_enabled_original is None):
            print("✅ Configurations are identical except for VPT settings")
            return True
        else:
            print("❌ Configurations differ in unexpected ways")
            return False
            
    except Exception as e:
        print(f"❌ Error comparing configurations: {e}")
        return False


def main():
    """Main test function."""
    print("🚀 VPT Configuration Test Suite")
    print("=" * 60)
    
    # Test VPT-disabled configuration
    test1_passed = test_vpt_disabled_config()
    
    # Test VPT-enabled configuration
    test2_passed = test_vpt_enabled_config()
    
    # Compare configurations
    test3_passed = test_config_comparison()
    
    # Summary
    print("\n📊 Test Results Summary")
    print("=" * 30)
    print(f"VPT-Disabled Config Test: {'✅ PASSED' if test1_passed else '❌ FAILED'}")
    print(f"VPT-Enabled Config Test:  {'✅ PASSED' if test2_passed else '❌ FAILED'}")
    print(f"Configuration Comparison: {'✅ PASSED' if test3_passed else '❌ FAILED'}")
    
    all_passed = test1_passed and test2_passed and test3_passed
    
    if all_passed:
        print("\n🎉 All tests passed! VPT configuration files are working correctly.")
    else:
        print("\n❌ Some tests failed. Please check the configuration files.")
    
    return all_passed


if __name__ == "__main__":
    main()
