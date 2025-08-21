#!/usr/bin/env python3
"""
Simple test script to verify VPT configuration files work correctly.
"""

import os
import sys
import torch

# Add the current directory to the path so we can import sam2 modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sam2.build_sam_vpt import build_sam2_vpt
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf


def test_config_loading():
    """Test that VPT configurations can be loaded."""
    print("🧪 Testing VPT Configuration Loading")
    print("=" * 50)
    
    configs_to_test = [
        ("sam2.1_hiera_b+_vpt_disabled.yaml", "configs", "VPT Disabled"),
        ("sam2.1_hiera_b+_vpt_enabled.yaml", "configs", "VPT Enabled"),
    ]
    
    for config_name, config_dir, description in configs_to_test:
        print(f"\n📋 Testing {description} Configuration")
        print("-" * 40)
        
        try:
            # Clear any existing Hydra initialization
            GlobalHydra.instance().clear()
            
            # Initialize Hydra config directory
            with initialize_config_dir(config_dir=os.path.abspath(config_dir), version_base=None):
                # Load the configuration
                cfg = compose(config_name=config_name)
                OmegaConf.resolve(cfg)
                
                print(f"✅ Configuration loaded: {config_name}")
                
                # Check VPT settings
                trunk_config = cfg.model.image_encoder.trunk
                vpt_enabled = trunk_config.get('vpt_enabled', None)
                vpt_num_tokens = trunk_config.get('vpt_num_tokens', None)
                
                print(f"   VPT enabled: {vpt_enabled}")
                print(f"   VPT num tokens: {vpt_num_tokens}")
                print(f"   Backbone class: {trunk_config._target_}")
                
                # Verify the configuration makes sense
                if "hiera_vpt" in trunk_config._target_:
                    print("✅ Using HieraVPT backbone")
                    if vpt_enabled is not None:
                        print(f"✅ VPT explicitly set to: {vpt_enabled}")
                    else:
                        print("⚠️  VPT setting not found")
                else:
                    print("⚠️  Not using HieraVPT backbone")
                
        except Exception as e:
            print(f"❌ Error loading {config_name}: {e}")
            return False
    
    return True


def test_model_creation():
    """Test that models can be created from VPT configurations."""
    print("\n🤖 Testing Model Creation")
    print("=" * 50)
    
    checkpoint_path = "checkpoints/sam2.1_hiera_base_plus.pt"
    
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return False
    
    configs_to_test = [
        ("sam2.1_hiera_b+_vpt_disabled.yaml", "configs", "VPT Disabled"),
        ("sam2.1_hiera_b+_vpt_enabled.yaml", "configs", "VPT Enabled"),
    ]
    
    for config_name, config_dir, description in configs_to_test:
        print(f"\n🔧 Testing Model Creation: {description}")
        print("-" * 40)
        
        try:
            # Clear any existing Hydra initialization
            GlobalHydra.instance().clear()
            
            # Initialize Hydra config directory
            with initialize_config_dir(config_dir=os.path.abspath(config_dir), version_base=None):
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                print(f"   Using device: {device}")
                
                # Create model
                model = build_sam2_vpt(config_name, checkpoint_path, device=device)
                print(f"✅ Model created successfully: {description}")
                
                # Check if it's using HieraVPT
                if hasattr(model, 'image_encoder') and hasattr(model.image_encoder, 'trunk'):
                    backbone_class = model.image_encoder.trunk.__class__.__name__
                    print(f"   Backbone class: {backbone_class}")
                    
                    if 'HieraVPT' in backbone_class:
                        print("✅ Using HieraVPT backbone")
                        
                        # Check VPT state
                        if hasattr(model.image_encoder.trunk, 'vpt_enabled'):
                            vpt_enabled = model.image_encoder.trunk.vpt_enabled
                            print(f"   VPT enabled: {vpt_enabled}")
                        else:
                            print("⚠️  VPT state not accessible")
                    else:
                        print("⚠️  Not using HieraVPT backbone")
                
        except Exception as e:
            print(f"❌ Error creating model for {description}: {e}")
            return False
    
    return True


def main():
    """Main test function."""
    print("🚀 VPT Configuration Test Suite (Simple)")
    print("=" * 60)
    
    # Test configuration loading
    test1_passed = test_config_loading()
    
    # Test model creation
    test2_passed = test_model_creation()
    
    # Summary
    print("\n📊 Test Results Summary")
    print("=" * 30)
    print(f"Configuration Loading: {'✅ PASSED' if test1_passed else '❌ FAILED'}")
    print(f"Model Creation:        {'✅ PASSED' if test2_passed else '❌ FAILED'}")
    
    all_passed = test1_passed and test2_passed
    
    if all_passed:
        print("\n🎉 All tests passed! VPT configuration files are working correctly.")
        print("\n📋 Available VPT Configurations:")
        print("   - sam2.1_hiera_b+_vpt_disabled.yaml: VPT explicitly disabled")
        print("   - sam2.1_hiera_b+_vpt_enabled.yaml: VPT explicitly enabled")
    else:
        print("\n❌ Some tests failed. Please check the configuration files.")
    
    return all_passed


if __name__ == "__main__":
    main()

