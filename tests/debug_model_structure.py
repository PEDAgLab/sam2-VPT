#!/usr/bin/env python3
"""
Debug script to inspect the model structure when VPT is enabled.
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


def inspect_model_structure():
    """Inspect the model structure to understand the parameter names."""
    print("🔍 Inspecting Model Structure")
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
            
            # Create model without loading checkpoint
            model = cfg.model._target_
            print(f"Model target: {model}")
            
            # Instantiate model
            from hydra.utils import instantiate
            model_instance = instantiate(cfg.model, _recursive_=True)
            
            print(f"Model class: {model_instance.__class__.__name__}")
            
            # Check if it's a VPT model
            if hasattr(model_instance, 'image_encoder') and hasattr(model_instance.image_encoder, 'trunk'):
                trunk = model_instance.image_encoder.trunk
                print(f"Trunk class: {trunk.__class__.__name__}")
                print(f"VPT enabled: {getattr(trunk, 'vpt_enabled', 'N/A')}")
                
                # Inspect the first few blocks
                if hasattr(trunk, 'blocks') and len(trunk.blocks) > 0:
                    print(f"\n📋 Inspecting first block structure:")
                    first_block = trunk.blocks[0]
                    print(f"First block class: {first_block.__class__.__name__}")
                    
                    # List all parameters in the first block
                    print(f"\nParameters in first block:")
                    for name, param in first_block.named_parameters():
                        print(f"  {name}: {param.shape}")
                    
                    # Check if it has attn attribute
                    if hasattr(first_block, 'attn'):
                        print(f"\nAttention module class: {first_block.attn.__class__.__name__}")
                        print(f"Parameters in attention module:")
                        for name, param in first_block.attn.named_parameters():
                            print(f"  {name}: {param.shape}")
                    
                    # Check if it has base_block attribute
                    if hasattr(first_block, 'base_block'):
                        print(f"\nBase block class: {first_block.base_block.__class__.__name__}")
                        print(f"Parameters in base block:")
                        for name, param in first_block.base_block.named_parameters():
                            print(f"  {name}: {param.shape}")
                
                # List all model parameters (first 20)
                print(f"\n📋 First 20 model parameters:")
                for i, (name, param) in enumerate(model_instance.named_parameters()):
                    if i >= 20:
                        break
                    print(f"  {name}: {param.shape}")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    inspect_model_structure()
