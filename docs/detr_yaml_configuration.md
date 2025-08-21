# DETRLight Configuration Guide

This guide explains how to configure DETRLight parameters using both programmatic configuration and YAML files with the existing OmegaConf/Hydra system.

## Overview

DETRLight parameters are now fully configurable through YAML files, allowing you to control:
- Manual vs automatic prompting
- Number of object classes to detect
- Whether to generate bounding boxes
- Number of prompts per detection
- Number of negative prompts per detection
- Number of detection tokens
- And many more parameters

## Configuration Approaches

### Programmatic Configuration (Recommended)

The easiest and most reliable approach is to use programmatic configuration:

```python
from sam2.build_sam_vpt_detr import build_sam2_vpt_detr_full

# Define DETRLight configuration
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
    # ... other parameters
}

# Build model
model = build_sam2_vpt_detr_full(
    config_file="sam2_hiera_s.yaml",
    ckpt_path=None,
    device="cuda",
    detr_head_config=detr_config,
    vpt_enabled=True,
    auto_prompt_mode=True,
    use_yaml_config=False,  # Important: use programmatic config
)
```

### YAML Configuration

For YAML-based configuration, you can create a custom configuration file. The DETRLight configuration should be under the `model.detr_head` section:

```yaml
model:
  detr_head:
    _target_: sam2.modeling.detr_lite_prompt_head.DETRLitePromptHead
    # Core DETRLight parameters
    d_model: 256
    num_queries: 100
    num_decoder_layers: 6
    nhead: 8
    dim_feedforward: 1024
    dropout: 0.1
    activation: "gelu"
    num_prompt_tokens: 1
    use_learned_pos_encoding: false
    aux_loss: false
    
    # Prompting configuration
    prompt_mode: "auto"  # "manual" or "auto"
    
    # Detection configuration
    num_classes: 80  # Number of object classes to detect
    generate_boxes: true  # Whether to generate bounding boxes
    objectness_threshold: 0.5  # Threshold for objectness scores
    
    # Prompt generation configuration
    prompts_per_detection: 1  # Number of prompts to generate per detection
    negative_prompts_per_detection: 0  # Number of negative prompts per detection
    num_detection_tokens: 1  # Number of detection tokens per prompt
    
    # Advanced configuration
    use_class_agnostic: false  # Whether to use class-agnostic detection
    enable_negative_sampling: false  # Whether to enable negative prompt sampling
    prompt_diversity_weight: 0.1  # Weight for prompt diversity loss
    box_confidence_threshold: 0.7  # Confidence threshold for box filtering
    
    # Training configuration
    focal_loss_alpha: 0.25  # Alpha parameter for focal loss
    focal_loss_gamma: 2.0  # Gamma parameter for focal loss
    box_loss_weight: 1.0  # Weight for box regression loss
    prompt_loss_weight: 1.0  # Weight for prompt generation loss
```

## Usage Examples

### Basic Usage (Programmatic)

```python
from sam2.build_sam_vpt_detr import build_sam2_vpt_detr_full

# Define configuration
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

# Build model
model = build_sam2_vpt_detr_full(
    config_file="sam2_hiera_s.yaml",
    ckpt_path=None,
    device="cuda",
    detr_head_config=detr_config,
    vpt_enabled=True,
    auto_prompt_mode=True,
    use_yaml_config=False,
)
```

### Runtime Configuration Modification

```python
# Modify configuration at runtime
model.set_detr_config(
    num_queries=50,
    prompts_per_detection=2,
    negative_prompts_per_detection=1,
    objectness_threshold=0.7,
    num_classes=20,
)

# Get current configuration
config = model.get_detr_config()
print(f"Number of queries: {config['num_queries']}")
```

### Using Hydra Overrides

```python
# Use Hydra overrides to modify configuration
hydra_overrides = [
    "++model.detr_head.num_queries=75",
    "++model.detr_head.num_classes=40",
    "++model.detr_head.prompts_per_detection=3",
    "++model.detr_head.generate_boxes=false",
]

model = build_sam2_vpt_detr(
    config_file="configs/sam2.1_hiera_b+_vpt_detr.yaml",
    auto_prompt_mode=True,
    vpt_enabled=True,
    use_yaml_config=True,
    hydra_overrides_extra=hydra_overrides,
    device="cuda"
)
```

### Mode Switching

```python
# Switch between manual and auto prompt modes
model.set_mode(auto_prompt_mode=False)  # Manual mode
model.set_mode(auto_prompt_mode=True)   # Auto mode

# Check current mode
print(f"Auto prompt mode: {model.auto_prompt_mode}")
```

## Key Configuration Parameters

### Prompting Configuration
- `prompt_mode`: "manual" or "auto" - Controls whether to use manual prompts or automatic DETRLight prompting

### Detection Configuration
- `num_classes`: Number of object classes to detect (default: 80)
- `generate_boxes`: Whether to generate bounding boxes (default: true)
- `objectness_threshold`: Threshold for objectness scores (default: 0.5)

### Prompt Generation Configuration
- `prompts_per_detection`: Number of prompts to generate per detection (default: 1)
- `negative_prompts_per_detection`: Number of negative prompts per detection (default: 0)
- `num_detection_tokens`: Number of detection tokens per prompt (default: 1)

### Advanced Configuration
- `use_class_agnostic`: Whether to use class-agnostic detection (default: false)
- `enable_negative_sampling`: Whether to enable negative prompt sampling (default: false)
- `prompt_diversity_weight`: Weight for prompt diversity loss (default: 0.1)
- `box_confidence_threshold`: Confidence threshold for box filtering (default: 0.7)

### Training Configuration
- `focal_loss_alpha`: Alpha parameter for focal loss (default: 0.25)
- `focal_loss_gamma`: Gamma parameter for focal loss (default: 2.0)
- `box_loss_weight`: Weight for box regression loss (default: 1.0)
- `prompt_loss_weight`: Weight for prompt generation loss (default: 1.0)

## Creating Custom Configurations

You can create custom YAML configurations using OmegaConf:

```python
from omegaconf import OmegaConf

custom_config = OmegaConf.create({
    "model": {
        "_target_": "sam2.modeling.sam2_vpt_detr_predictor.SAM2VPTDETRPredictor",
        "detr_head": {
            "_target_": "sam2.modeling.detr_lite_prompt_head.DETRLitePromptHead",
            "num_queries": 25,
            "num_classes": 10,
            "prompts_per_detection": 2,
            # ... other parameters
        },
        "vpt_enabled": True,
        "auto_prompt_mode": True,
    }
})

# Save to file
OmegaConf.save(custom_config, "my_custom_config.yaml")

# Use the custom configuration
model = build_sam2_vpt_detr(
    config_file="my_custom_config.yaml",
    auto_prompt_mode=True,
    vpt_enabled=True,
    use_yaml_config=True,
    device="cuda"
)
```

## Benefits of YAML Configuration

1. **Declarative**: All parameters are clearly defined in one place
2. **Version Control**: Configuration changes can be tracked in git
3. **Reproducibility**: Exact same configuration can be used across experiments
4. **Flexibility**: Easy to create different configurations for different use cases
5. **Integration**: Works seamlessly with existing OmegaConf/Hydra infrastructure
6. **Runtime Modification**: Can still modify parameters at runtime when needed

## Running Examples

See `examples/detr_yaml_config_example.py` for comprehensive examples of all the features described above.
