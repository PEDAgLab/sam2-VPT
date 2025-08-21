# Visual Prompt Tuning (VPT) for SAM2

This repository contains an implementation of Visual Prompt Tuning (VPT) for the SAM2 model, specifically designed for the Hiera backbone. VPT allows efficient adaptation of the SAM2 model to domain-specific tasks by training only a small number of prompt parameters while keeping the backbone frozen.

## Overview

Visual Prompt Tuning introduces learnable prompt tokens that are injected into the attention mechanism of transformer blocks. Our implementation uses a **wrapper-based approach** that:

- ✅ Keeps the original SAM2 backbone completely untouched and frozen
- ✅ Uses thin wrapper classes to inject KV-only prompt tokens
- ✅ Preserves all spatial relationships and window operations
- ✅ Enables easy enable/disable of VPT functionality
- ✅ Stores VPT weights separately from base model weights

## Architecture

### Wrapper-Based Design

```
Original Hiera Backbone (Frozen)
├── MultiScaleBlock 1
├── MultiScaleBlock 2
├── ...
└── MultiScaleBlock N

VPT Wrappers (Trainable)
├── MultiScaleBlockVPTWrapper 1
│   └── MultiScaleAttentionVPTWrapper
│       ├── Prompt Tokens (8-16 per block)
│       └── KV Projection Layer
├── MultiScaleBlockVPTWrapper 2
└── ...
```

### KV-Only Prompt Injection

Our implementation uses **KV-only augmentation** where:
- **Q (Query)**: Remains tied to the H×W image grid
- **K/V (Key/Value)**: Augmented with learnable prompt tokens
- **Benefits**: Preserves spatial geometry and window operations

## Files

### Core Implementation

- `sam2/modeling/backbones/vpt_wrappers.py` - Wrapper classes for VPT integration
- `sam2/modeling/backbones/hiera_vpt.py` - VPT-enhanced Hiera backbone
- `sam2/modeling/backbones/vpt_utils.py` - Utility functions for VPT operations

### Configuration and Testing

- `configs/sam2_vpt_disabled.yaml` - Configuration for SAM2 with VPT disabled
- `tests/test_hiera_vpt.py` - Comprehensive test suite
- `test_base_functionality.py` - Simple test script for base functionality

## Usage

### Basic Usage

```python
from sam2.modeling.backbones.hiera_vpt import HieraVPT
from sam2.modeling.backbones.vpt_utils import create_vpt_optimizer

# Create VPT-enhanced model
model = HieraVPT(
    embed_dim=96,
    stages=(2, 3, 16, 3),
    vpt_enabled=True,
    vpt_num_tokens=16
)

# Load base weights (frozen)
model.load_state_dict(torch.load("hiera_base.pt"), strict=False)

# Create optimizer for VPT parameters only
optimizer = create_vpt_optimizer(model, learning_rate=1e-3)

# Training loop
for batch in dataloader:
    outputs = model(batch['images'])
    loss = criterion(outputs, batch['targets'])
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### Enable/Disable VPT

```python
# Enable VPT
model.enable_vpt(num_prompts=16)

# Disable VPT (restores original blocks)
model.disable_vpt()

# Check VPT state
vpt_info = model.get_vpt_info()
print(vpt_info)
```

### Save/Load VPT Weights

```python
# Save VPT weights to separate file
model.save_vpt_weights("task_specific.vpt.pt", extra_meta={"task": "segmentation"})

# Load VPT weights (automatically enables VPT)
model.load_vpt_weights("task_specific.vpt.pt")
```

### Parameter Management

```python
# Get only VPT parameters for optimizer
vpt_params = list(model.vpt_parameters())

# Count parameters
from sam2.modeling.backbones.vpt_utils import count_vpt_parameters
param_counts = count_vpt_parameters(model)
print(f"VPT parameters: {param_counts['vpt_parameters']:,}")
print(f"Total parameters: {param_counts['total_parameters']:,}")
```

## Testing

### Run Base Functionality Tests

```bash
# Run the simple test script
python test_base_functionality.py

# Run comprehensive unit tests
python -m pytest tests/test_hiera_vpt.py -v
```

### Test Categories

1. **Base Functionality**: Tests that base Hiera works correctly
2. **VPT Disabled**: Tests that HieraVPT with VPT disabled behaves identically to base Hiera
3. **VPT Enabled**: Tests VPT functionality and gradient flow
4. **Wrapper Classes**: Tests individual wrapper components
5. **Utility Functions**: Tests VPT utility functions
6. **Weight Management**: Tests saving/loading VPT weights

### Expected Test Output

```
2024-01-01 12:00:00 - INFO - Testing base Hiera functionality...
2024-01-01 12:00:01 - INFO - Base Hiera outputs: 4 feature maps
2024-01-01 12:00:01 - INFO -   Output 0: shape torch.Size([2, 192, 64, 64])
2024-01-01 12:00:01 - INFO -   Output 1: shape torch.Size([2, 384, 32, 32])
2024-01-01 12:00:01 - INFO -   Output 2: shape torch.Size([2, 768, 16, 16])
2024-01-01 12:00:01 - INFO -   Output 3: shape torch.Size([2, 768, 8, 8])
2024-01-01 12:00:01 - INFO - ✅ Base Hiera test passed!
...
2024-01-01 12:00:05 - INFO - 🎉 All tests passed! Base functionality is working correctly.
```

## Configuration

### SAM2 with VPT Disabled

Use `configs/sam2_vpt_disabled.yaml` to run SAM2 without VPT:

```yaml
model:
  image_encoder:
    vpt:
      enabled: false
      num_tokens: 16  # Not used when disabled
```

### SAM2 with VPT Enabled

```yaml
model:
  image_encoder:
    vpt:
      enabled: true
      num_tokens: 16
      init_scale: 1e-3
      init_method: "normal"
      weights_path: "path/to/vpt_weights.vpt.pt"  # Optional
```

## Performance

### Parameter Efficiency

- **Base SAM2**: ~100M parameters
- **VPT (16 tokens)**: ~65K additional parameters
- **Efficiency**: Only 0.065% additional parameters

### Memory Overhead

```python
from sam2.modeling.backbones.vpt_utils import estimate_memory_overhead

overhead = estimate_memory_overhead(
    num_prompts=16,
    embedding_dim=256,
    num_blocks=24,
    batch_size=1
)

print(f"Total VPT overhead: {overhead['total_overhead_mb']:.2f} MB")
```

### Training Efficiency

- **Frozen Backbone**: No gradients computed for base parameters
- **VPT Only**: Gradients flow only to prompt parameters
- **Memory**: Significantly reduced memory usage compared to full fine-tuning

## Best Practices

### 1. Prompt Count Selection

- **Start with 8-16 tokens** per block
- **Ablate**: Test with 4, 8, 16, 32 tokens
- **Balance**: More tokens = better performance but higher computational cost

### 2. Learning Rate

- **VPT parameters**: Use higher learning rate (1e-3 to 1e-2)
- **Base model**: Keep frozen (learning rate = 0)

### 3. Initialization

- **Small scale**: Use 1e-3 to 1e-4 initialization scale
- **Methods**: Try "normal", "uniform", or "xavier" initialization

### 4. Weight Management

- **Separate files**: Always save VPT weights separately
- **Metadata**: Include task information in saved weights
- **Versioning**: Track SAM2 version compatibility

### 5. Validation

- **Gradient flow**: Verify only VPT parameters receive gradients
- **Shape invariance**: Ensure outputs match original model shapes
- **Memory usage**: Monitor VPT memory overhead

## Troubleshooting

### Common Issues

1. **VPT parameters not training**
   - Check that `model.vpt_enabled` is True
   - Verify gradient flow with `verify_gradient_flow(model)`

2. **Shape mismatches**
   - Ensure prompt dimensions match block output dimensions
   - Check that window operations are compatible

3. **Memory issues**
   - Reduce batch size or number of prompt tokens
   - Use gradient checkpointing if needed

4. **Loading VPT weights fails**
   - Check that VPT is enabled before loading
   - Verify file format and metadata

### Debug Commands

```python
# Check VPT state
print(model.get_vpt_info())

# Verify gradient flow
results = verify_gradient_flow(model)
print(results)

# Count parameters
counts = count_vpt_parameters(model)
print(counts)

# Check device placement
for name, param in model.named_parameters():
    if 'attn.prompts' in name:
        print(f"{name}: {param.device}")
```

## Integration with SAM2

### Model Factory Integration

```python
def build_sam2_model(config):
    # Build base SAM2 model
    model = SAM2(config)
    
    # Enable VPT if configured
    if config.model.image_encoder.vpt.enabled:
        model.image_encoder.enable_vpt(
            num_prompts=config.model.image_encoder.vpt.num_tokens
        )
        
        # Load VPT weights if specified
        if config.model.image_encoder.vpt.weights_path:
            model.image_encoder.load_vpt_weights(
                config.model.image_encoder.vpt.weights_path
            )
    
    return model
```

### Training Loop Integration

```python
# Create optimizer for VPT parameters only
if model.image_encoder.vpt_enabled:
    optimizer = create_vpt_optimizer(
        model.image_encoder,
        learning_rate=config.vpt.training.learning_rate
    )
else:
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate)
```

## Contributing

When contributing to the VPT implementation:

1. **Add tests** for new functionality
2. **Update documentation** for API changes
3. **Verify gradient flow** for new components
4. **Test memory usage** for performance impact
5. **Maintain backward compatibility** with base SAM2

## License

This implementation follows the same license as the original SAM2 model.
