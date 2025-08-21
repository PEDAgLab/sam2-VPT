#!/usr/bin/env python3
"""
Example script demonstrating how to use DETRLight with configuration.

This shows how to:
1. Use the existing OmegaConf/Hydra system
2. Configure DETRLight parameters programmatically
3. Switch between manual and auto prompting modes
4. Modify configuration parameters at runtime
"""

import torch
from omegaconf import OmegaConf
from sam2.build_sam_vpt_detr import build_sam2_vpt_detr_full


def example_basic_usage():
    """Example of basic usage with programmatic configuration."""
    print("=== Basic DETRLight Usage with Programmatic Config ===")
    
    # Use programmatic configuration
    detr_config = {
        'd_model': 256,
        'num_queries': 100,
        'num_decoder_layers': 6,
        'nhead': 8,
        'dim_feedforward': 1024,
        'dropout': 0.1,
        'activation': "gelu",
        'num_prompt_tokens': 1,
        'use_learned_pos_encoding': False,
        'aux_loss': False,
        'prompt_mode': "auto",
        'num_classes': 80,
        'generate_boxes': True,
        'objectness_threshold': 0.5,
        'prompts_per_detection': 1,
        'negative_prompts_per_detection': 0,
        'num_detection_tokens': 1,
        'use_class_agnostic': False,
        'enable_negative_sampling': False,
        'prompt_diversity_weight': 0.1,
        'box_confidence_threshold': 0.7,
        'focal_loss_alpha': 0.25,
        'focal_loss_gamma': 2.0,
        'box_loss_weight': 1.0,
        'prompt_loss_weight': 1.0,
    }
    
    # Build model with auto prompt mode enabled
    model = build_sam2_vpt_detr_full(
        config_file="sam2_hiera_s.yaml",
        ckpt_path=None,
        device="cpu",
        detr_head_config=detr_config,
        vpt_enabled=True,
        auto_prompt_mode=True,
        use_yaml_config=False,  # Use programmatic configuration
    )
    
    print(f"Model built successfully!")
    print(f"Auto prompt mode: {model.auto_prompt_mode}")
    print(f"VPT enabled: {model.vpt_enabled}")
    
    # Get current DETRLight configuration
    detr_config = model.get_detr_config()
    if detr_config:
        print(f"Number of queries: {detr_config['num_queries']}")
        print(f"Number of classes: {detr_config['num_classes']}")
        print(f"Generate boxes: {detr_config['generate_boxes']}")
        print(f"Prompts per detection: {detr_config['prompts_per_detection']}")


def example_runtime_config_modification():
    """Example of modifying configuration at runtime."""
    print("\n=== Runtime Configuration Modification ===")
    
    # Build model with basic config
    detr_config = {
        'd_model': 256,
        'num_queries': 100,
        'num_decoder_layers': 6,
        'num_prompt_tokens': 1,
        'aux_loss': False,
        'prompt_mode': "auto",
        'num_classes': 80,
        'generate_boxes': True,
        'objectness_threshold': 0.5,
        'prompts_per_detection': 1,
        'negative_prompts_per_detection': 0,
        'num_detection_tokens': 1,
    }
    
    model = build_sam2_vpt_detr_full(
        config_file="sam2_hiera_s.yaml",
        ckpt_path=None,
        device="cpu",
        detr_head_config=detr_config,
        vpt_enabled=True,
        auto_prompt_mode=True,
        use_yaml_config=False,  # Use programmatic configuration
    )
    
    # Modify DETRLight configuration at runtime
    model.set_detr_config(
        num_queries=50,  # Reduce number of queries
        prompts_per_detection=2,  # Generate 2 prompts per detection
        negative_prompts_per_detection=1,  # Add 1 negative prompt
        objectness_threshold=0.7,  # Increase threshold
        num_classes=20,  # Reduce number of classes
    )
    
    # Verify changes
    detr_config = model.get_detr_config()
    print(f"Modified number of queries: {detr_config['num_queries']}")
    print(f"Modified prompts per detection: {detr_config['prompts_per_detection']}")
    print(f"Negative prompts per detection: {detr_config['negative_prompts_per_detection']}")
    print(f"Modified objectness threshold: {detr_config['objectness_threshold']}")


def example_mode_switching():
    """Example of switching between manual and auto prompt modes."""
    print("\n=== Mode Switching Example ===")
    
    # Build model with auto prompt mode
    detr_config = {
        'd_model': 256,
        'num_queries': 100,
        'num_decoder_layers': 6,
        'num_prompt_tokens': 1,
        'aux_loss': False,
        'prompt_mode': "auto",
        'num_classes': 80,
        'generate_boxes': True,
        'objectness_threshold': 0.5,
        'prompts_per_detection': 1,
        'negative_prompts_per_detection': 0,
        'num_detection_tokens': 1,
    }
    
    model = build_sam2_vpt_detr_full(
        config_file="sam2_hiera_s.yaml",
        ckpt_path=None,
        device="cpu",
        detr_head_config=detr_config,
        vpt_enabled=True,
        auto_prompt_mode=True,
        use_yaml_config=False,  # Use programmatic configuration
    )
    
    print(f"Initial mode - Auto prompt: {model.auto_prompt_mode}")
    
    # Switch to manual mode
    model.set_mode(auto_prompt_mode=False)
    print(f"Switched to manual mode - Auto prompt: {model.auto_prompt_mode}")
    
    # Switch back to auto mode
    model.set_mode(auto_prompt_mode=True)
    print(f"Switched back to auto mode - Auto prompt: {model.auto_prompt_mode}")


def example_different_configurations():
    """Example of different DETRLight configurations."""
    print("\n=== Different Configuration Examples ===")
    
    # Configuration 1: High precision, few objects
    config_high_precision = {
        'd_model': 256,
        'num_queries': 25,  # Few queries
        'num_decoder_layers': 4,  # Fewer layers
        'num_prompt_tokens': 2,  # More tokens per prompt
        'aux_loss': False,
        'prompt_mode': "auto",
        'num_classes': 10,  # Few classes
        'generate_boxes': True,
        'objectness_threshold': 0.8,  # High threshold
        'prompts_per_detection': 1,
        'negative_prompts_per_detection': 0,
        'num_detection_tokens': 1,
        'box_confidence_threshold': 0.9,  # High confidence
    }
    
    print("Configuration 1: High precision, few objects")
    print(f"  - Queries: {config_high_precision['num_queries']}")
    print(f"  - Classes: {config_high_precision['num_classes']}")
    print(f"  - Objectness threshold: {config_high_precision['objectness_threshold']}")
    
    # Configuration 2: High recall, many objects
    config_high_recall = {
        'd_model': 256,
        'num_queries': 200,  # Many queries
        'num_decoder_layers': 8,  # More layers
        'num_prompt_tokens': 1,  # Fewer tokens per prompt
        'aux_loss': False,
        'prompt_mode': "auto",
        'num_classes': 80,  # Many classes
        'generate_boxes': True,
        'objectness_threshold': 0.3,  # Low threshold
        'prompts_per_detection': 2,  # Multiple prompts per detection
        'negative_prompts_per_detection': 1,  # Include negative prompts
        'num_detection_tokens': 1,
        'box_confidence_threshold': 0.5,  # Lower confidence
    }
    
    print("Configuration 2: High recall, many objects")
    print(f"  - Queries: {config_high_recall['num_queries']}")
    print(f"  - Classes: {config_high_recall['num_classes']}")
    print(f"  - Objectness threshold: {config_high_recall['objectness_threshold']}")
    print(f"  - Prompts per detection: {config_high_recall['prompts_per_detection']}")
    
    # Configuration 3: Class-agnostic detection
    config_class_agnostic = {
        'd_model': 256,
        'num_queries': 100,
        'num_decoder_layers': 6,
        'num_prompt_tokens': 1,
        'aux_loss': False,
        'prompt_mode': "auto",
        'num_classes': 1,  # Single class
        'generate_boxes': True,
        'objectness_threshold': 0.5,
        'prompts_per_detection': 1,
        'negative_prompts_per_detection': 0,
        'num_detection_tokens': 1,
        'use_class_agnostic': True,  # Class-agnostic
    }
    
    print("Configuration 3: Class-agnostic detection")
    print(f"  - Classes: {config_class_agnostic['num_classes']}")
    print(f"  - Class-agnostic: {config_class_agnostic['use_class_agnostic']}")


def example_yaml_style_config():
    """Example of creating YAML-style configuration programmatically."""
    print("\n=== YAML-Style Configuration Example ===")
    
    # Create a configuration that mimics YAML structure
    yaml_style_config = {
        # Core DETRLight parameters
        'd_model': 256,
        'num_queries': 100,
        'num_decoder_layers': 6,
        'nhead': 8,
        'dim_feedforward': 1024,
        'dropout': 0.1,
        'activation': "gelu",
        'num_prompt_tokens': 1,
        'use_learned_pos_encoding': False,
        'aux_loss': False,
        
        # Prompting configuration
        'prompt_mode': "auto",  # "manual" or "auto"
        
        # Detection configuration
        'num_classes': 80,  # Number of object classes to detect
        'generate_boxes': True,  # Whether to generate bounding boxes
        'objectness_threshold': 0.5,  # Threshold for objectness scores
        
        # Prompt generation configuration
        'prompts_per_detection': 1,  # Number of prompts to generate per detection
        'negative_prompts_per_detection': 0,  # Number of negative prompts per detection
        'num_detection_tokens': 1,  # Number of detection tokens per prompt
        
        # Advanced configuration
        'use_class_agnostic': False,  # Whether to use class-agnostic detection
        'enable_negative_sampling': False,  # Whether to enable negative prompt sampling
        'prompt_diversity_weight': 0.1,  # Weight for prompt diversity loss
        'box_confidence_threshold': 0.7,  # Confidence threshold for box filtering
        
        # Training configuration
        'focal_loss_alpha': 0.25,  # Alpha parameter for focal loss
        'focal_loss_gamma': 2.0,  # Gamma parameter for focal loss
        'box_loss_weight': 1.0,  # Weight for box regression loss
        'prompt_loss_weight': 1.0,  # Weight for prompt generation loss
    }
    
    print("YAML-style configuration created with all parameters:")
    for key, value in yaml_style_config.items():
        print(f"  {key}: {value}")
    
    # Use this configuration
    model = build_sam2_vpt_detr_full(
        config_file="sam2_hiera_s.yaml",
        ckpt_path=None,
        device="cpu",
        detr_head_config=yaml_style_config,
        vpt_enabled=True,
        auto_prompt_mode=True,
        use_yaml_config=False,  # Use programmatic configuration
    )
    
    print(f"Model built with YAML-style configuration!")
    print(f"Configuration parameters: {len(yaml_style_config)}")


if __name__ == "__main__":
    print("DETRLight Configuration Examples")
    print("=" * 50)
    
    try:
        example_basic_usage()
        example_runtime_config_modification()
        example_mode_switching()
        example_different_configurations()
        example_yaml_style_config()
        
        print("\n" + "=" * 50)
        print("All examples completed successfully!")
        
    except Exception as e:
        print(f"Error running examples: {e}")
        import traceback
        traceback.print_exc()
