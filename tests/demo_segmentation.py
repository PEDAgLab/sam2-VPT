#!/usr/bin/env python3
"""
Demo script for SAM2 image segmentation using SAM2ImagePredictor with VPT support.
This script demonstrates segmentation with both VPT disabled and enabled modes.
"""

import os
import sys
import numpy as np
import torch
import cv2
from PIL import Image
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

# Add the current directory to the path so we can import sam2 modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sam2.build_sam import build_sam2
from sam2.build_sam_vpt import build_sam2_vpt
from sam2.sam2_image_predictor import SAM2ImagePredictor


def load_image(image_path):
    """Load and preprocess image for SAM2."""
    # Load image using PIL
    image = Image.open(image_path).convert('RGB')
    
    # Convert to numpy array
    image_np = np.array(image)
    
    print(f"Loaded image: {image_path}")
    print(f"Image shape: {image_np.shape}")
    
    return image_np, image


def visualize_masks(image, masks, scores, point_coords=None, point_labels=None, box=None, title="SAM2 Segmentation Results"):
    """Visualize the predicted masks with the original image using Plotly."""
    # Create subplot layout
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=['Original Image', 'Input Prompts', 'Bounding Box', 
                       'Mask 1', 'Mask 2', 'Mask 3'],
        specs=[[{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Show original image
    fig.add_trace(
        go.Image(z=image, name='Original Image'),
        row=1, col=1
    )
    
    # Show prompts if provided
    if point_coords is not None:
        # Add image with points
        fig.add_trace(
            go.Image(z=image, name='Image with Points'),
            row=1, col=2
        )
        
        # Add point markers
        for i, (coord, label) in enumerate(zip(point_coords, point_labels)):
            color = 'red' if label == 1 else 'blue'
            fig.add_trace(
                go.Scatter(
                    x=[coord[0]], y=[coord[1]],
                    mode='markers',
                    marker=dict(size=15, color=color, line=dict(width=2, color='white')),
                    name=f'Point {i+1} ({"FG" if label == 1 else "BG"})',
                    showlegend=False
                ),
                row=1, col=2
            )
    
    # Show bounding box if provided
    if box is not None:
        # Add image with box
        fig.add_trace(
            go.Image(z=image, name='Image with Box'),
            row=1, col=3
        )
        
        # Add bounding box
        x1, y1, x2, y2 = box
        fig.add_trace(
            go.Scatter(
                x=[x1, x2, x2, x1, x1],
                y=[y1, y1, y2, y2, y1],
                mode='lines',
                line=dict(color='red', width=3),
                name='Bounding Box',
                showlegend=False
            ),
            row=1, col=3
        )
    
    # Show predicted masks
    for i in range(min(3, len(masks))):
        row = 2
        col = i + 1
        
        mask = masks[i]
        score = scores[i]
        
        # Create overlay
        overlay = image.copy()
        mask_colored = np.zeros_like(image)
        mask_colored[mask > 0] = [255, 0, 0]  # Red mask
        
        overlay = cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0)
        
        fig.add_trace(
            go.Image(z=overlay, name=f'Mask {i+1} (Score: {score:.3f})'),
            row=row, col=col
        )
    
    # Update layout
    fig.update_layout(
        title=title,
        height=800,
        width=1200,
        showlegend=False
    )
    
    # Update axes
    for i in range(1, 3):
        for j in range(1, 4):
            fig.update_xaxes(showticklabels=False, row=i, col=j)
            fig.update_yaxes(showticklabels=False, row=i, col=j)
    
    # Show the plot in browser
    fig.show(renderer="browser")


def run_sam_vpt_disabled(image_path, checkpoint_path):
    """Run SAM2 segmentation with VPT disabled (standard mode)."""
    print("🔧 Running SAM2 with VPT DISABLED")
    print("=" * 50)
    
    # Load image
    print("📸 Loading image...")
    image_np, image_pil = load_image(image_path)
    
    # Initialize SAM2 model with VPT disabled
    print("🤖 Loading SAM2 model (VPT disabled)...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    try:
        # Clear any existing Hydra initialization
        GlobalHydra.instance().clear()
        
        # Initialize Hydra config directory
        with initialize_config_dir(config_dir=os.path.abspath("configs"), version_base=None):
            model = build_sam2_vpt("sam2.1_hiera_b+_vpt_disabled.yaml", checkpoint_path, device=device)
            predictor = SAM2ImagePredictor(model)
            print("✅ Model loaded successfully (VPT disabled)!")
            
            # Check VPT status
            if hasattr(model, 'image_encoder') and hasattr(model.image_encoder, 'trunk'):
                vpt_enabled = getattr(model.image_encoder.trunk, 'vpt_enabled', False)
                print(f"   VPT enabled: {vpt_enabled}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None, None
    
    # Set image for prediction
    print("🔄 Setting image for prediction...")
    predictor.set_image(image_np)
    
    # Run predictions
    print("🎯 Running predictions...")
    
    # Single point prompt
    point_coords = np.array([[image_np.shape[1] // 2, image_np.shape[0] // 2]])
    point_labels = np.array([1])
    
    masks, scores, logits = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=True
    )
    
    print(f"   Generated {len(masks)} masks with scores: {scores}")
    
    return masks, scores, point_coords, point_labels


def run_sam_vpt_enabled(image_path, checkpoint_path):
    """Run SAM2 segmentation with VPT enabled."""
    print("🔧 Running SAM2 with VPT ENABLED")
    print("=" * 50)
    
    # Load image
    print("📸 Loading image...")
    image_np, image_pil = load_image(image_path)
    
    # Initialize SAM2 model with VPT enabled
    print("🤖 Loading SAM2 model (VPT enabled)...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    try:
        # Clear any existing Hydra initialization
        GlobalHydra.instance().clear()
        
        # Initialize Hydra config directory
        with initialize_config_dir(config_dir=os.path.abspath("configs"), version_base=None):
            model = build_sam2_vpt("sam2.1_hiera_b+_vpt_enabled.yaml", checkpoint_path, device=device)
            predictor = SAM2ImagePredictor(model)
            print("✅ Model loaded successfully (VPT enabled)!")
            
            # Check VPT status
            if hasattr(model, 'image_encoder') and hasattr(model.image_encoder, 'trunk'):
                vpt_enabled = getattr(model.image_encoder.trunk, 'vpt_enabled', False)
                vpt_num_tokens = getattr(model.image_encoder.trunk, 'vpt_num_tokens', 0)
                print(f"   VPT enabled: {vpt_enabled}")
                print(f"   VPT num tokens: {vpt_num_tokens}")
                
                # Count VPT parameters
                vpt_params = list(model.image_encoder.trunk.vpt_parameters())
                print(f"   VPT parameters: {len(vpt_params)}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None, None
    
    # Set image for prediction
    print("🔄 Setting image for prediction...")
    predictor.set_image(image_np)
    
    # Run predictions
    print("🎯 Running predictions...")
    
    # Single point prompt
    point_coords = np.array([[image_np.shape[1] // 2, image_np.shape[0] // 2]])
    point_labels = np.array([1])
    
    masks, scores, logits = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=True
    )
    
    print(f"   Generated {len(masks)} masks with scores: {scores}")
    
    return masks, scores, point_coords, point_labels


def compare_vpt_modes(image_path, checkpoint_path):
    """Compare segmentation results between VPT disabled and enabled modes."""
    print("🔄 Comparing VPT Disabled vs Enabled")
    print("=" * 60)
    
    # Run both modes
    print("\n1️⃣ Running VPT Disabled mode...")
    masks_disabled, scores_disabled, coords_disabled, labels_disabled = run_sam_vpt_disabled(image_path, checkpoint_path)
    
    print("\n2️⃣ Running VPT Enabled mode...")
    masks_enabled, scores_enabled, coords_enabled, labels_enabled = run_sam_vpt_enabled(image_path, checkpoint_path)
    
    if masks_disabled is None or masks_enabled is None:
        print("❌ Failed to run one or both modes")
        return
    
    # Load image for visualization
    image_np, _ = load_image(image_path)
    
    # Visualize comparison
    print("\n🎨 Visualizing comparison...")
    
    # Create comparison visualization
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=['Original Image', 'VPT Disabled - Mask 1', 'VPT Disabled - Mask 2',
                       'Input Point', 'VPT Enabled - Mask 1', 'VPT Enabled - Mask 2'],
        specs=[[{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Original image
    fig.add_trace(
        go.Image(z=image_np, name='Original Image'),
        row=1, col=1
    )
    
    # VPT Disabled masks
    for i in range(min(2, len(masks_disabled))):
        mask = masks_disabled[i]
        score = scores_disabled[i]
        
        overlay = image_np.copy()
        mask_colored = np.zeros_like(image_np)
        mask_colored[mask > 0] = [255, 0, 0]  # Red mask
        overlay = cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0)
        
        fig.add_trace(
            go.Image(z=overlay, name=f'VPT Disabled Mask {i+1} (Score: {score:.3f})'),
            row=1, col=i+2
        )
    
    # Input point
    fig.add_trace(
        go.Image(z=image_np, name='Input Point'),
        row=2, col=1
    )
    
    # Add point marker
    if coords_disabled is not None:
        fig.add_trace(
            go.Scatter(
                x=[coords_disabled[0][0]], y=[coords_disabled[0][1]],
                mode='markers',
                marker=dict(size=15, color='red', line=dict(width=2, color='white')),
                name='Input Point',
                showlegend=False
            ),
            row=2, col=1
        )
    
    # VPT Enabled masks
    for i in range(min(2, len(masks_enabled))):
        mask = masks_enabled[i]
        score = scores_enabled[i]
        
        overlay = image_np.copy()
        mask_colored = np.zeros_like(image_np)
        mask_colored[mask > 0] = [0, 255, 0]  # Green mask (different color)
        overlay = cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0)
        
        fig.add_trace(
            go.Image(z=overlay, name=f'VPT Enabled Mask {i+1} (Score: {score:.3f})'),
            row=2, col=i+2
        )
    
    # Update layout
    fig.update_layout(
        title="SAM2 VPT Comparison: Disabled vs Enabled",
        height=800,
        width=1200,
        showlegend=False
    )
    
    # Update axes
    for i in range(1, 3):
        for j in range(1, 4):
            fig.update_xaxes(showticklabels=False, row=i, col=j)
            fig.update_yaxes(showticklabels=False, row=i, col=j)
    
    # Show the plot
    fig.show(renderer="browser")
    
    # Print comparison summary
    print("\n📊 Comparison Summary:")
    print("-" * 30)
    print(f"VPT Disabled - Best score: {max(scores_disabled):.3f}")
    print(f"VPT Enabled  - Best score: {max(scores_enabled):.3f}")
    print(f"Score difference: {max(scores_enabled) - max(scores_disabled):.3f}")


def main():
    """Main demo function."""
    print("🚀 SAM2 Image Segmentation Demo with VPT Support")
    print("=" * 60)
    
    # Configuration
    image_path = "notebooks/images/cars.jpg"  # You can change this to trucks.jpg or groceries.jpg
    checkpoint_path = "checkpoints/sam2.1_hiera_base_plus.pt"  # Local checkpoint
    
    # Check if files exist
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        print("Available images in notebooks/images/:")
        for img in os.listdir("notebooks/images"):
            print(f"  - {img}")
        return
    
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        print("Please download the SAM2 checkpoint and place it in the checkpoints/ directory")
        return
    
    # Run comparison
    compare_vpt_modes(image_path, checkpoint_path)
    
    print("\n✅ Demo completed successfully!")
    print("\n💡 Tips:")
    print("   - VPT disabled: Standard SAM2 behavior")
    print("   - VPT enabled: Uses learnable prompt tokens for adaptation")
    print("   - Try different images: cars.jpg, truck.jpg, groceries.jpg")
    print("   - Experiment with different point coordinates")
    print("   - VPT parameters can be fine-tuned for specific domains")


if __name__ == "__main__":
    main()
