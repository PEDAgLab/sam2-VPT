#!/usr/bin/env python3
"""
Debug script to see what parameters are being loaded successfully.
"""

import os
import sys
import torch

# Add the current directory to the path so we can import sam2 modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sam2.build_sam_vpt import _load_checkpoint_vpt
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf
from hydra.utils import instantiate


def debug_checkpoint_mapping():
    """Debug the checkpoint mapping to see what's working."""
    print("🔍 Debugging Checkpoint Mapping")
    print("=" * 50)
    
    config_name = "sam2.1_hiera_b+_vpt_enabled.yaml"
    config_dir = "configs"
    checkpoint_path = "checkpoints/sam2.1_hiera_base_plus.pt"
    
    try:
        # Clear any existing Hydra initialization
        GlobalHydra.instance().clear()
        
        # Initialize Hydra config directory
        with initialize_config_dir(config_dir=os.path.abspath(config_dir), version_base=None):
            # Load the configuration
            cfg = compose(config_name=config_name)
            OmegaConf.resolve(cfg)
            
            print(f"✅ Configuration loaded: {config_name}")
            
            # Create model
            model = instantiate(cfg.model, _recursive_=True)
            print(f"Model class: {model.__class__.__name__}")
            
            # Check if it's a VPT model
            if hasattr(model, 'image_encoder') and hasattr(model.image_encoder, 'trunk'):
                trunk = model.image_encoder.trunk
                print(f"Trunk class: {trunk.__class__.__name__}")
                print(f"VPT enabled: {getattr(trunk, 'vpt_enabled', 'N/A')}")
                
                # Load checkpoint manually to see what happens
                print(f"\n📋 Loading checkpoint manually...")
                _load_checkpoint_vpt(model, checkpoint_path)
                
                # Check what parameters were loaded successfully
                print(f"\n📋 Checking loaded parameters...")
                total_params = 0
                loaded_params = 0
                
                for name, param in model.named_parameters():
                    total_params += 1
                    if param.requires_grad:
                        loaded_params += 1
                        print(f"  ✅ {name}: {param.shape} (requires_grad)")
                    else:
                        print(f"  ❌ {name}: {param.shape} (no grad)")
                
                print(f"\n📊 Summary:")
                print(f"  Total parameters: {total_params}")
                print(f"  Loaded parameters: {loaded_params}")
                print(f"  Success rate: {loaded_params/total_params*100:.1f}%")
                
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    debug_checkpoint_mapping()
