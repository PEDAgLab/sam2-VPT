# SAM2 Comprehensive Comparison Test

This script provides a comprehensive comparison between different SAM2 configurations, testing both VPT (Visual Prompt Tuning) and DETRLight auto-prompting capabilities.

## Overview

The comparison script tests four different SAM2 configurations:

1. **Normal SAM2**: Standard SAM2 with point prompts
2. **SAM2 + VPT**: SAM2 with VPT-enabled backbone using point prompts  
3. **SAM2 + VPT + DETRLight (Manual)**: VPT backbone with DETRLight head in manual mode
4. **SAM2 + VPT + DETRLight (Auto)**: VPT backbone with DETRLight head in auto-prompt mode

## Features

- **Mode Selection**: Test manual prompts, auto prompts, or both
- **Visual Comparison**: Generate side-by-side visualizations
- **Performance Metrics**: Measure inference times for each configuration
- **Real/Synthetic Images**: Load custom images or use built-in synthetic test images
- **Detailed Reporting**: Comprehensive summary of results and model performance

## Installation

Make sure you have the SAM2 VPT environment set up with required dependencies:

```bash
conda activate sam3  # or your SAM2 environment

# Install additional dependencies for visualization
pip install plotly kaleido  # kaleido for static image export (optional)
```

## Usage

### Basic Usage

```bash
# Test manual prompt mode only
python tests/comprehensive_sam_comparison.py --mode manual

# Test auto prompt mode only  
python tests/comprehensive_sam_comparison.py --mode auto

# Test both modes
python tests/comprehensive_sam_comparison.py --mode both
```

### With Custom Image

```bash
# Use your own image
python tests/comprehensive_sam_comparison.py --mode both --image path/to/your/image.jpg

# Save visualization
python tests/comprehensive_sam_comparison.py --mode both --save-viz results.png
```

### Advanced Options

```bash
# Use different model configuration
python tests/comprehensive_sam_comparison.py --mode both --config sam2_hiera_b+.yaml

# Run on CPU
python tests/comprehensive_sam_comparison.py --mode both --device cpu

# Skip visualization
python tests/comprehensive_sam_comparison.py --mode both --no-viz
```

## Command Line Arguments

- `--mode {manual,auto,both}`: Test mode selection (default: both)
- `--image PATH`: Path to test image (creates synthetic if not found)
- `--device {cuda,cpu}`: Device for inference (default: cuda)
- `--config CONFIG`: SAM2 config file to use (default: sam2_hiera_s.yaml)
- `--save-viz PATH`: Save visualization to file (optional)
- `--no-viz`: Skip visualization generation

## Example Output

```
🚀 SAM2 Comprehensive Comparison Test
==================================================
Mode: both
Device: cuda
Config: sam2_hiera_s.yaml
Image: demo_image.jpg

🔄 Loading SAM models...
   ✅ Normal SAM2 loaded
   ✅ SAM2 + VPT loaded
   ✅ SAM2 + VPT + DETRLight (manual) loaded
   ✅ SAM2 + VPT + DETRLight (auto) loaded
🎯 Loaded 4/4 models successfully

🎯 Testing manual prompt mode...
   ✅ normal: 4 points → torch.Size([3, 1024, 1024]) masks (245.5ms)
   ✅ vpt: 4 points → torch.Size([1, 3, 256, 256]) masks (4.8ms)
   ✅ vpt_detr_manual: 4 points → torch.Size([1, 3, 256, 256]) masks (4.1ms)

🤖 Testing auto prompt mode...
   ✅ vpt_detr_auto: Auto → torch.Size([1, 3, 256, 256]) masks (63.5ms) | 50 detections

======================================================================
📊 COMPARISON SUMMARY
======================================================================

🎯 Manual Prompt Mode:
   ✅ normal: 4 points → torch.Size([3, 1024, 1024]) masks (245.5ms)
   ✅ vpt: 4 points → torch.Size([1, 3, 256, 256]) masks (4.8ms)
   ✅ vpt_detr_manual: 4 points → torch.Size([1, 3, 256, 256]) masks (4.1ms)

🤖 Auto Prompt Mode:
   ✅ vpt_detr_auto: Auto → torch.Size([1, 3, 256, 256]) masks (63.5ms) | 50 detections

📋 Models Loaded: 4/4
   normal: ✅ Loaded
   vpt: ✅ Loaded
   vpt_detr_manual: ✅ Loaded
   vpt_detr_auto: ✅ Loaded
======================================================================

📊 Creating visualization...
   💾 Visualization saved to: comparison_results.png

✨ Comparison completed!
```

## Performance Notes

- **Normal SAM2**: Higher resolution output (1024x1024) but slower inference
- **VPT Models**: Faster inference due to efficient backbone and lower resolution (256x256)
- **Auto Mode**: Additional overhead for DETRLight object detection but no manual prompting needed
- **Manual Mode**: Faster per-mask generation but requires manual point selection

## Visualization

The script generates interactive Plotly visualizations showing:

- **Original image**
- **Manual prompt results** with point locations and generated masks (color overlays)
- **Auto prompt results** with detected bounding boxes and automatically generated masks
- **Inference times** for each configuration displayed in subplot titles
- **Interactive features**: Zoom, pan, hover for detailed inspection

The visualization:
- Opens automatically in your default web browser (`renderer='browser'`)
- Saves as interactive HTML file for sharing
- Optionally saves as static PNG/JPG (requires `kaleido` package)

## Troubleshooting

### Common Issues

1. **Config file not found**: Make sure you're using the correct config filename
   ```bash
   # Correct
   --config sam2_hiera_s.yaml
   
   # Incorrect  
   --config sam2.1/sam2.1_hiera_s.yaml
   ```

2. **CUDA memory issues**: Try using a smaller model or CPU
   ```bash
   --config sam2_hiera_t.yaml --device cpu
   ```

3. **Missing dependencies**: Ensure plotly is installed for visualization
   ```bash
   pip install plotly kaleido
   ```

### Model Availability

Different models may be available depending on your setup:
- `sam2_hiera_t.yaml` - Tiny (fastest)
- `sam2_hiera_s.yaml` - Small (default)
- `sam2_hiera_b+.yaml` - Base+ (better quality)
- `sam2_hiera_l.yaml` - Large (best quality)

## Integration

This script can be easily integrated into your own projects:

```python
from tests.comprehensive_sam_comparison import SAMComparison

# Create comparison instance
comparison = SAMComparison(device="cuda", config_file="sam2_hiera_s.yaml")

# Load models
comparison.load_models(mode="both")

# Load your image
image_tensor, image_np = comparison.load_and_preprocess_image("your_image.jpg")

# Test models
manual_results = comparison.test_manual_prompts(image_tensor, image_np)
auto_results = comparison.test_auto_prompts(image_tensor, image_np)

# Generate visualization
comparison.visualize_results(image_np, manual_results, auto_results)
```

## Contributing

Feel free to extend this script with additional model configurations or analysis features. The modular design makes it easy to add new SAM2 variants or testing modes.
