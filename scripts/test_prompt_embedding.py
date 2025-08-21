#!/usr/bin/env python3
"""
Test script for SAM prompt embedding functionality.
This script demonstrates how to load the SAM prompt embedder and generate
prompts from points and boxes.
"""

import torch
import numpy as np
from typing import Optional, Tuple
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image

# Import SAM2 components
from sam2.build_sam import build_sam2
from sam2.modeling.sam.prompt_encoder import PromptEncoder
from sam2.sam2_image_predictor import SAM2ImagePredictor


def create_test_image(height: int = 512, width: int = 512) -> np.ndarray:
    """Create a simple test image with some shapes."""
    # Create a white background
    image = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    # Add a red circle
    center_y, center_x = height // 3, width // 3
    radius = 50
    y, x = np.ogrid[:height, :width]
    mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
    image[mask] = [255, 0, 0]  # Red
    
    # Add a blue rectangle
    rect_y1, rect_y2 = height // 2, height // 2 + 80
    rect_x1, rect_x2 = width // 2, width // 2 + 120
    image[rect_y1:rect_y2, rect_x1:rect_x2] = [0, 0, 255]  # Blue
    
    return image


def test_prompt_encoder_directly():
    """Test the prompt encoder directly without loading the full SAM model."""
    print("=== Testing Prompt Encoder Directly ===")
    
    # Create a simple prompt encoder instance
    embed_dim = 256
    image_embedding_size = (64, 64)  # SAM2 uses 64x64 feature maps
    input_image_size = (1024, 1024)  # SAM2 input size
    mask_in_chans = 16
    
    prompt_encoder = PromptEncoder(
        embed_dim=embed_dim,
        image_embedding_size=image_embedding_size,
        input_image_size=input_image_size,
        mask_in_chans=mask_in_chans
    )
    
    print(f"Prompt encoder created with embed_dim={embed_dim}")
    print(f"Image embedding size: {image_embedding_size}")
    print(f"Input image size: {input_image_size}")
    
    # Test with points
    print("\n--- Testing Point Prompts ---")
    batch_size = 2
    num_points = 3
    
    # Create point coordinates (x, y) in pixel coordinates
    point_coords = torch.tensor([
        [[100, 150], [200, 250], [300, 350]],  # Batch 1: 3 points
        [[150, 200], [250, 300], [350, 400]]   # Batch 2: 3 points
    ], dtype=torch.float32)
    
    # Create point labels: 1 for positive, 0 for negative, -1 for padding
    point_labels = torch.tensor([
        [1, 0, 1],  # Batch 1: positive, negative, positive
        [0, 1, 0]   # Batch 2: negative, positive, negative
    ], dtype=torch.int32)
    
    print(f"Point coordinates shape: {point_coords.shape}")
    print(f"Point labels shape: {point_labels.shape}")
    print(f"Point coordinates: {point_coords}")
    print(f"Point labels: {point_labels}")
    
    # Generate embeddings
    sparse_embeddings, dense_embeddings = prompt_encoder(
        points=(point_coords, point_labels),
        boxes=None,
        masks=None
    )
    
    print(f"Sparse embeddings shape: {sparse_embeddings.shape}")
    print(f"Dense embeddings shape: {dense_embeddings.shape}")
    print(f"Sparse embeddings norm: {torch.norm(sparse_embeddings, dim=-1)}")
    
    # Test with boxes
    print("\n--- Testing Box Prompts ---")
    
    # Create box coordinates in XYXY format
    boxes = torch.tensor([
        [50, 50, 200, 200],   # Batch 1: one box
        [100, 100, 300, 300]  # Batch 2: one box
    ], dtype=torch.float32)
    
    print(f"Box coordinates shape: {boxes.shape}")
    print(f"Box coordinates: {boxes}")
    
    # Generate embeddings for boxes
    sparse_embeddings_boxes, dense_embeddings_boxes = prompt_encoder(
        points=None,
        boxes=boxes,
        masks=None
    )
    
    print(f"Box sparse embeddings shape: {sparse_embeddings_boxes.shape}")
    print(f"Box dense embeddings shape: {dense_embeddings_boxes.shape}")
    
    # Test with both points and boxes
    print("\n--- Testing Points + Boxes ---")
    
    sparse_embeddings_combined, dense_embeddings_combined = prompt_encoder(
        points=(point_coords, point_labels),
        boxes=boxes,
        masks=None
    )
    
    print(f"Combined sparse embeddings shape: {sparse_embeddings_combined.shape}")
    print(f"Combined dense embeddings shape: {dense_embeddings_combined.shape}")
    
    return prompt_encoder


def test_sam2_predictor():
    """Test the full SAM2 predictor with prompt embedding."""
    print("\n=== Testing SAM2 Predictor ===")
    
    try:
        # Try to load a pretrained model
        print("Loading SAM2 model...")
        predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2-hiera-tiny")
        print("✓ SAM2 model loaded successfully!")
        
        # Create a test image
        test_image = create_test_image()
        print(f"Created test image with shape: {test_image.shape}")
        
        # Set the image in the predictor
        predictor.set_image(test_image)
        print("✓ Image set in predictor")
        
        # Test point prompts
        print("\n--- Testing Point Prediction ---")
        point_coords = np.array([[100, 150], [200, 250]])  # Two points
        point_labels = np.array([1, 0])  # Positive and negative
        
        masks, scores, logits = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True
        )
        
        print(f"Generated masks shape: {masks.shape}")
        print(f"Mask scores: {scores}")
        print(f"Mask logits shape: {logits.shape}")
        
        # Test box prompts
        print("\n--- Testing Box Prediction ---")
        boxes = np.array([[50, 50, 200, 200]])  # One box in XYXY format
        
        masks_boxes, scores_boxes, logits_boxes = predictor.predict(
            boxes=boxes,
            multimask_output=True
        )
        
        print(f"Box masks shape: {masks_boxes.shape}")
        print(f"Box scores: {scores_boxes}")
        print(f"Box logits shape: {logits_boxes.shape}")
        
        return predictor
        
    except Exception as e:
        print(f"✗ Error loading SAM2 model: {e}")
        print("This might be due to missing model files or dependencies.")
        print("You can still test the prompt encoder directly.")
        return None


def visualize_prompts(image: np.ndarray, point_coords: Optional[np.ndarray] = None, 
                     point_labels: Optional[np.ndarray] = None,
                     boxes: Optional[np.ndarray] = None):
    """Visualize the prompts on the image using Plotly."""
    # Create the main image trace
    fig = go.Figure()
    
    # Add the image
    fig.add_trace(go.Image(
        z=image,
        name='Test Image'
    ))
    
    # Add points
    if point_coords is not None and point_labels is not None:
        positive_points = []
        negative_points = []
        
        for i, (coord, label) in enumerate(zip(point_coords, point_labels)):
            if label == 1:  # Positive point
                positive_points.append(coord)
            elif label == 0:  # Negative point
                negative_points.append(coord)
        
        # Add positive points (green)
        if positive_points:
            pos_coords = np.array(positive_points)
            fig.add_trace(go.Scatter(
                x=pos_coords[:, 0],
                y=pos_coords[:, 1],
                mode='markers',
                marker=dict(
                    color='green',
                    size=15,
                    symbol='circle',
                    line=dict(color='white', width=2)
                ),
                name='Positive Points',
                showlegend=True
            ))
        
        # Add negative points (red)
        if negative_points:
            neg_coords = np.array(negative_points)
            fig.add_trace(go.Scatter(
                x=neg_coords[:, 0],
                y=neg_coords[:, 1],
                mode='markers',
                marker=dict(
                    color='red',
                    size=15,
                    symbol='circle',
                    line=dict(color='white', width=2)
                ),
                name='Negative Points',
                showlegend=True
            ))
    
    # Add boxes
    if boxes is not None:
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            # Create rectangle corners
            rect_x = [x1, x2, x2, x1, x1]
            rect_y = [y1, y1, y2, y2, y1]
            
            fig.add_trace(go.Scatter(
                x=rect_x,
                y=rect_y,
                mode='lines',
                line=dict(color='blue', width=3),
                name=f'Box {i+1}' if i == 0 else None,
                showlegend=True if i == 0 else False
            ))
    
    # Update layout
    fig.update_layout(
        title='Test Image with SAM Prompts',
        xaxis=dict(
            showgrid=False,
            showticklabels=False,
            range=[0, image.shape[1]]
        ),
        yaxis=dict(
            showgrid=False,
            showticklabels=False,
            range=[image.shape[0], 0],  # Invert y-axis to match image coordinates
            scaleanchor="x",
            scaleratio=1
        ),
        width=800,
        height=600,
        showlegend=True
    )
    
    # Show the plot in browser
    fig.show(renderer='browser')


def main():
    """Main function to run all tests."""
    print("SAM2 Prompt Embedding Test Script")
    print("=" * 50)
    
    # Test 1: Direct prompt encoder
    prompt_encoder = test_prompt_encoder_directly()
    
    # Test 2: Full SAM2 predictor (if available)
    predictor = test_sam2_predictor()
    
    # Test 3: Visualization
    print("\n=== Visualization Test ===")
    test_image = create_test_image()
    
    # Create some test prompts
    point_coords = np.array([[100, 150], [200, 250], [300, 350]])
    point_labels = np.array([1, 0, 1])  # Positive, negative, positive
    boxes = np.array([[50, 50, 200, 200], [250, 250, 400, 400]])
    
    print("Creating visualization...")
    visualize_prompts(test_image, point_coords, point_labels, boxes)
    
    print("\n=== Test Summary ===")
    print("✓ Prompt encoder functionality tested")
    if predictor is not None:
        print("✓ Full SAM2 predictor tested")
    else:
        print("⚠ Full SAM2 predictor not available (check model files)")
    print("✓ Visualization created")
    
    print("\nTest completed successfully!")


if __name__ == "__main__":
    main()
