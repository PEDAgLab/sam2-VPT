#!/usr/bin/env python3
"""
Example usage of SAM2 with VPT and DETRLight
"""

import torch
import torch.nn as nn
from sam2.build_sam_vpt_detr import (
    build_sam2_vpt_detr,
    build_sam2_vpt_only,
    build_sam2_detr_only,
    build_sam2_vpt_detr_full,
    build_sam2_hf_vpt_detr,
)


def example_manual_mode():
    """Example of using manual prompt mode with VPT backbone."""
    print("=== Manual Mode with VPT Backbone ===")
    
    # Build model with VPT enabled but manual prompt mode
    model = build_sam2_vpt_only(
        config_file="sam2_hiera_s.yaml",
        ckpt_path=None,  # Will use default checkpoint
        device="cuda",
        vpt_enabled=True,
    )
    
    print(f"Model mode config: {model.get_mode_config()}")
    
    # Create sample image
    image = torch.randn(1, 3, 1024, 1024).cuda()
    
    # Manual prompt mode - need to provide prompts
    point_coords = torch.tensor([[[500, 500]]]).cuda()  # Single point
    point_labels = torch.tensor([[1]]).cuda()  # Positive point
    
    with torch.no_grad():
        masks, logits = model(
            image=image,
            point_coords=point_coords,
            point_labels=point_labels,
            return_logits=True,
        )
    
    print(f"Generated {masks.shape[0]} masks")
    print(f"Mask shape: {masks.shape}")
    print(f"Logits shape: {logits.shape}")


def example_auto_mode():
    """Example of using auto prompt mode with DETRLight."""
    print("\n=== Auto Mode with DETRLight ===")
    
    # Build model with DETRLight enabled
    detr_config = {
        'd_model': 256,
        'num_queries': 50,  # Fewer queries for faster inference
        'num_decoder_layers': 4,
        'num_prompt_tokens': 1,
        'aux_loss': False,
    }
    
    model = build_sam2_detr_only(
        config_file="sam2_hiera_s.yaml",
        ckpt_path=None,
        device="cuda",
        detr_head_config=detr_config,
        use_yaml_config=False,  # Use programmatic configuration
    )
    
    print(f"Model mode config: {model.get_mode_config()}")
    
    # Create sample image
    image = torch.randn(1, 3, 1024, 1024).cuda()
    
    # Auto prompt mode - no manual prompts needed
    with torch.no_grad():
        masks, logits = model(
            image=image,
            return_logits=True,
        )
    
    print(f"Generated {masks.shape[0]} masks automatically")
    print(f"Mask shape: {masks.shape}")
    print(f"Logits shape: {logits.shape}")
    
    # Get DETRLight predictions without generating masks
    predictions = model.get_detr_predictions(image)
    print(f"DETRLight detected {predictions['objectness_scores'].shape[1]} objects")
    print(f"Objectness scores shape: {predictions['objectness_scores'].shape}")
    print(f"Boxes shape: {predictions['boxes'].shape}")
    print(f"Prompt embeddings shape: {predictions['prompt_embeddings'].shape}")


def example_full_mode():
    """Example of using both VPT and DETRLight."""
    print("\n=== Full Mode with VPT + DETRLight ===")
    
    # Build model with both VPT and DETRLight
    detr_config = {
        'd_model': 256,
        'num_queries': 100,
        'num_decoder_layers': 6,
        'num_prompt_tokens': 1,
        'aux_loss': True,  # Enable auxiliary losses for training
    }
    
    model = build_sam2_vpt_detr_full(
        config_file="sam2_hiera_s.yaml",
        ckpt_path=None,
        device="cuda",
        detr_head_config=detr_config,
        use_yaml_config=False,  # Use programmatic configuration
    )
    
    print(f"Model mode config: {model.get_mode_config()}")
    
    # Create sample image
    image = torch.randn(1, 3, 1024, 1024).cuda()
    
    # Test auto prompt mode
    print("Testing auto prompt mode...")
    with torch.no_grad():
        masks, logits = model(
            image=image,
            return_logits=True,
        )
    
    print(f"Auto mode generated {masks.shape[0]} masks")
    
    # Switch to manual mode
    print("Switching to manual mode...")
    model.set_mode(auto_prompt_mode=False)
    
    # Manual prompt mode
    point_coords = torch.tensor([[[300, 300], [700, 700]]]).cuda()  # Two points
    point_labels = torch.tensor([[1, 1]]).cuda()  # Both positive
    
    with torch.no_grad():
        masks, logits = model(
            image=image,
            point_coords=point_coords,
            point_labels=point_labels,
            return_logits=True,
        )
    
    print(f"Manual mode generated {masks.shape[0]} masks")
    
    # Switch back to auto mode
    print("Switching back to auto mode...")
    model.set_mode(auto_prompt_mode=True)
    
    with torch.no_grad():
        masks, logits = model(
            image=image,
            return_logits=True,
        )
    
    print(f"Auto mode generated {masks.shape[0]} masks")


def example_huggingface():
    """Example of using Hugging Face models."""
    print("\n=== Hugging Face Model ===")
    
    try:
        # Build model from Hugging Face
        model = build_sam2_hf_vpt_detr(
            model_id="facebook/sam2-hiera-small",
            vpt_enabled=True,
            auto_prompt_mode=True,
            device="cuda",
        )
        
        print(f"Model mode config: {model.get_mode_config()}")
        
        # Create sample image
        image = torch.randn(1, 3, 1024, 1024).cuda()
        
        with torch.no_grad():
            masks, logits = model(
                image=image,
                return_logits=True,
            )
        
        print(f"HF model generated {masks.shape[0]} masks")
        
    except Exception as e:
        print(f"HF model loading failed: {e}")
        print("This is expected if the model is not available or requires authentication")


def example_training_mode():
    """Example of training configuration."""
    print("\n=== Training Mode ===")
    
    # Build model in training mode with auxiliary losses
    detr_config = {
        'd_model': 256,
        'num_queries': 100,
        'num_decoder_layers': 6,
        'num_prompt_tokens': 1,
        'aux_loss': True,  # Important for training
    }
    
    model = build_sam2_vpt_detr(
        config_file="sam2_hiera_s.yaml",
        ckpt_path=None,
        device="cuda",
        mode="train",  # Training mode
        vpt_enabled=True,
        auto_prompt_mode=True,
        detr_head_config=detr_config,
        use_yaml_config=False,  # Use programmatic configuration
    )
    
    print(f"Model mode config: {model.get_mode_config()}")
    print(f"Model training mode: {model.training}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Get DETRLight parameters specifically
    detr_params = sum(p.numel() for p in model.detr_head.parameters())
    print(f"DETRLight parameters: {detr_params:,}")


if __name__ == "__main__":
    print("SAM2 VPT + DETRLight Examples")
    print("=" * 50)
    
    # Run examples
    example_manual_mode()
    example_auto_mode()
    example_full_mode()
    example_huggingface()
    example_training_mode()
    
    print("\n" + "=" * 50)
    print("All examples completed!")

