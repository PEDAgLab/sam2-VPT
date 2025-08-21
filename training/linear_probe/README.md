# SAM2 Linear Probe Training

This directory contains the training setup for SAM2 Linear Probe on the ViViD-5k dataset.

## Overview

The linear probe training uses a frozen SAM2 backbone with VPT (Visual Prompt Tuning) enabled and trains only a simple linear head for binary segmentation. This approach allows for efficient fine-tuning while maintaining the powerful feature representations learned by SAM2.

## Files Structure

```
training/linear_probe/
├── __init__.py                 # Package initialization
├── vivid5k_dataset.py         # ViViD-5k dataset loader
├── losses.py                  # Loss functions for binary segmentation
├── train_linear_probe.py      # Main training script
├── run_training.py            # Simple training runner
├── test_setup.py              # Test script for basic setup
├── test_splits.py             # Test script for train/val splits
├── test_vpt_training.py       # Test script for VPT training
└── README.md                  # This file
```

## Configuration

The training is configured via `configs/linear_probe_vivid5k.yaml`. Key configuration options:

### Model Configuration
- `freeze_backbone: true` - Freezes SAM2 backbone parameters
- `vpt_enabled: true` - Enables Visual Prompt Tuning
- `vpt_num_tokens: 16` - Number of VPT tokens per block
- `train_vpt: true` - Enables VPT parameter training
- `vpt_lr_multiplier: 0.1` - Learning rate multiplier for VPT parameters

### Dataset Configuration
- `annotation_path` - Path to ViViD-5k annotations
- `image_dir` - Path to ViViD-5k images
- `image_size: 1024` - Input image size
- `max_objects_per_image: 10` - Maximum objects per image
- **Train/Val Split**: Uses 80% of data for training, 20% for validation (deterministic split based on image_id)

### Training Configuration
- `batch_size: 8` - Training batch size
- `num_epochs: 100` - Number of training epochs
- `lr: 0.0001` - Learning rate
- `use_amp: true` - Mixed precision training
- `save_vpt_separately: true` - Save VPT weights separately
- `vpt_checkpoint_dir: checkpoints/vpt` - Directory for VPT weights

## Usage

### 1. Basic Training

```bash
# Run training with default configuration
python training/linear_probe/run_training.py

# Or use the executable directly
./training/linear_probe/run_training.py
```

### 2. Custom Configuration

```bash
# Use custom configuration file
python training/linear_probe/run_training.py --config path/to/config.yaml

# Specify GPU device
python training/linear_probe/run_training.py --gpu 1
```

### 3. Resume Training

```bash
# Resume from checkpoint
python training/linear_probe/run_training.py --checkpoint checkpoints/linear_probe/checkpoint_epoch_10.pth

# Resume with VPT weights
python training/linear_probe/run_training.py --vpt-checkpoint checkpoints/vpt/best_vpt_weights.pth
```

## Dataset Requirements

The training expects the ViViD-5k dataset in the following structure:

```
/media/jonathan/datadisk1/vivid-5k/ViViD-5k/
├── data/
│   ├── anns/
│   │   └── instances_updated_fixed_clean_robust_no_corrupted.json
│   └── images/
│       └── [image files]
```

### Data Splits

The dataset automatically creates train/validation splits:
- **Training**: 80% of available samples (limited to 1000 for faster training)
- **Validation**: 20% of available samples (limited to 200 for faster validation)
- **Split Method**: Deterministic split based on sorted image_id to ensure consistency
- **No Overlap**: Train and validation sets use completely different images

## Output

### Checkpoints
- Regular checkpoints: `checkpoints/linear_probe/checkpoint_epoch_X.pth`
- Best checkpoint: `checkpoints/linear_probe/best_checkpoint.pth`
- VPT weights: `checkpoints/vpt/vpt_weights_epoch_X.pth`
- Best VPT weights: `checkpoints/vpt/best_vpt_weights.pth`

### Logs
- Training logs: `logs/linear_probe/`
- TensorBoard logs: `logs/linear_probe/` (if enabled)

### Model Weights
The saved checkpoints contain:
- Linear probe head weights (trainable)
- Optimizer and scheduler states
- Training configuration

**VPT Weights** (saved separately):
- VPT parameters (if enabled and trainable)
- Training metadata (epoch, best metric, etc.)
- VPT configuration (number of tokens, learning rate multiplier)

**Note**: SAM2 backbone weights are NOT saved since they are frozen during training.

## Training Features

### Loss Functions
- **BCE Loss**: Binary Cross Entropy with sigmoid
- **Dice Loss**: Dice coefficient loss for segmentation
- **Combined Loss**: BCE + Dice loss (default)
- **Focal Loss**: For handling class imbalance

### Metrics
- **Dice Score**: Segmentation overlap metric
- **IoU Score**: Intersection over Union
- **Training Loss**: Combined loss value

### Optimization
- **AdamW Optimizer**: With weight decay
- **Cosine Annealing**: Learning rate scheduling
- **Mixed Precision**: Automatic mixed precision (AMP)
- **Gradient Scaling**: For numerical stability

## Model Architecture

The linear probe consists of:

1. **SAM2 Backbone**: Frozen HieraVPT backbone with VPT enabled
2. **Linear Head**: Simple 1x1 convolution + bilinear upsampling
3. **Output**: Binary segmentation masks

### Trainable Parameters
- Linear probe head weights (~1K parameters)
- VPT tokens (~16K parameters per block) - **only when VPT training is enabled**
- Total trainable parameters: ~1-2M (vs ~100M+ for full model)

**VPT Training Modes:**
- **Head-only**: Only linear probe head is trained (~1K parameters)
- **VPT + Head**: Both VPT tokens and head are trained (~1-2M parameters)

## Performance Tips

1. **Batch Size**: Adjust based on GPU memory
2. **Image Size**: 1024x1024 is recommended for good performance
3. **Mixed Precision**: Enabled by default for faster training
4. **Data Loading**: Use multiple workers for faster data loading
5. **Checkpointing**: Regular checkpoints every 5 epochs

## Troubleshooting

### Common Issues

1. **Out of Memory**: Reduce batch size or image size
2. **Slow Training**: Enable mixed precision, increase num_workers
3. **Poor Convergence**: Adjust learning rate, try different loss weights
4. **Data Loading Errors**: Check file paths and permissions

### Debug Mode

For debugging, you can modify the dataset to use fewer samples:

```python
# In vivid5k_dataset.py, reduce the sample limits
if self.split == 'train':
    samples = samples[:100]  # Use only 100 samples
elif self.split == 'val':
    samples = samples[:20]   # Use only 20 samples
```

## Example Training Commands

### Head-only Training (Default)
```bash
python training/linear_probe/run_training.py \
    --config configs/linear_probe_vivid5k.yaml \
    --gpu 0
```

### VPT Training
```bash
python training/linear_probe/run_training.py \
    --config configs/linear_probe_vivid5k_vpt.yaml \
    --gpu 0
```

### Resume VPT Training
```bash
python training/linear_probe/run_training.py \
    --config configs/linear_probe_vivid5k_vpt.yaml \
    --gpu 0 \
    --vpt-checkpoint checkpoints/vpt/best_vpt_weights.pth
```

### Resume Full Training
```bash
python training/linear_probe/run_training.py \
    --config configs/linear_probe_vivid5k_vpt.yaml \
    --gpu 0 \
    --checkpoint checkpoints/linear_probe/best_checkpoint.pth \
    --vpt-checkpoint checkpoints/vpt/best_vpt_weights.pth
```

## VPT Training Features

### What is VPT?
Visual Prompt Tuning (VPT) adds learnable prompt tokens to the attention layers of the SAM2 backbone. These tokens can be trained to adapt the model to specific tasks while keeping the main backbone frozen.

### VPT Benefits
- **Efficient Adaptation**: Only ~1-2M parameters are trained vs ~100M+ for full fine-tuning
- **Task-Specific**: VPT tokens learn task-specific representations
- **Modular**: VPT weights can be saved/loaded independently
- **Performance**: Often improves performance over head-only training

### VPT Configuration
- **VPT Tokens**: 16 tokens per attention block (configurable)
- **Learning Rate**: Typically 0.1x the head learning rate
- **Training**: VPT tokens are trained alongside the linear probe head
