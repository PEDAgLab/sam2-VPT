#!/usr/bin/env python3
"""
Simple demo script for SAM2 image segmentation using SAM2ImagePredictor.
This script uses OpenCV for visualization instead of matplotlib.
"""

import os
import sys
import numpy as np
import torch
import cv2

# Add the current directory to the path so we can import sam2 modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


def load_image(image_path):
    """Load and preprocess image for SAM2."""
    # Load image using OpenCV
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    print(f"Loaded image: {image_path}")
    print(f"Image shape: {image_rgb.shape}")
    
    return image_rgb


def visualize_mask(image, mask, score, prompt_type="Point"):
    """Visualize a single mask with the original image."""
    # Create a colored mask
    colored_mask = np.zeros_like(image)
    colored_mask[mask > 0] = [255, 0, 0]  # Red mask
    
    # Create overlay
    overlay = cv2.addWeighted(image, 0.7, colored_mask, 0.3, 0)
    
    # Convert back to BGR for OpenCV display
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    
    # Add text with score
    text = f"{prompt_type} - Score: {score:.3f}"
    cv2.putText(overlay_bgr, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    return overlay_bgr


def draw_points(image, point_coords, point_labels):
    """Draw points on the image."""
    image_with_points = image.copy()
    
    for coord, label in zip(point_coords, point_labels):
        color = (0, 0, 255) if label == 1 else (255, 0, 0)  # Red for FG, Blue for BG
        cv2.circle(image_with_points, (int(coord[0]), int(coord[1])), 10, color, -1)
        cv2.circle(image_with_points, (int(coord[0]), int(coord[1])), 12, (255, 255, 255), 2)
    
    return image_with_points


def draw_box(image, box):
    """Draw bounding box on the image."""
    image_with_box = image.copy()
    x1, y1, x2, y2 = box.astype(int)
    cv2.rectangle(image_with_box, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return image_with_box


def main():
    """Main demo function."""
    print("🚀 SAM2 Image Segmentation Demo (Simple Version)")
    print("=" * 50)
    
    # Configuration
    image_path = "notebooks/images/cars.jpg"  # You can change this to trucks.jpg or groceries.jpg
    config_path = "configs/sam2.1/sam2.1_hiera_l.yaml"
    checkpoint_path = "checkpoints/sam2.1_hiera_large.pt"
    
    # Check if files exist
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        print("Available images in notebooks/images/:")
        for img in os.listdir("notebooks/images"):
            print(f"  - {img}")
        return
    
    if not os.path.exists(config_path):
        print(f"❌ Config not found: {config_path}")
        return
        
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        print("Please download the SAM2 checkpoint and place it in the checkpoints/ directory")
        return
    
    # Load image
    print("📸 Loading image...")
    image_rgb = load_image(image_path)
    
    # Initialize SAM2 model
    print("🤖 Loading SAM2 model...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    try:
        model = build_sam2(config_path, checkpoint_path, device=device)
        predictor = SAM2ImagePredictor(model)
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Set image for prediction
    print("🔄 Setting image for prediction...")
    predictor.set_image(image_rgb)
    
    # 1. Single point prompt (foreground)
    print("\n1. Single point prompt (foreground)...")
    point_coords = np.array([[image_rgb.shape[1] // 2, image_rgb.shape[0] // 2]])  # Center of image
    point_labels = np.array([1])  # Foreground
    
    masks1, scores1, logits1 = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=True
    )
    
    print(f"   Generated {len(masks1)} masks with scores: {scores1}")
    
    # Show original image with points
    image_with_points = draw_points(image_rgb, point_coords, point_labels)
    image_with_points_bgr = cv2.cvtColor(image_with_points, cv2.COLOR_RGB2BGR)
    cv2.imshow("Original Image with Points", image_with_points_bgr)
    
    # Show best mask
    best_mask_idx = np.argmax(scores1)
    best_mask = masks1[best_mask_idx]
    best_score = scores1[best_mask_idx]
    
    mask_overlay = visualize_mask(image_rgb, best_mask, best_score, "Single Point")
    cv2.imshow("Best Mask (Single Point)", mask_overlay)
    
    print(f"   Best mask score: {best_score:.3f}")
    print("   Press any key to continue...")
    cv2.waitKey(0)
    
    # 2. Multiple point prompts
    print("\n2. Multiple point prompts...")
    point_coords2 = np.array([
        [image_rgb.shape[1] // 2, image_rgb.shape[0] // 2],  # Center
        [image_rgb.shape[1] // 2 + 50, image_rgb.shape[0] // 2],  # Right of center
        [image_rgb.shape[1] // 2, image_rgb.shape[0] // 2 + 50],  # Below center
    ])
    point_labels2 = np.array([1, 1, 1])  # All foreground
    
    masks2, scores2, logits2 = predictor.predict(
        point_coords=point_coords2,
        point_labels=point_labels2,
        multimask_output=False  # Single mask for multiple points
    )
    
    print(f"   Generated {len(masks2)} masks with scores: {scores2}")
    
    # Show multiple points
    image_with_multiple_points = draw_points(image_rgb, point_coords2, point_labels2)
    image_with_multiple_points_bgr = cv2.cvtColor(image_with_multiple_points, cv2.COLOR_RGB2BGR)
    cv2.imshow("Image with Multiple Points", image_with_multiple_points_bgr)
    
    # Show mask
    mask_overlay2 = visualize_mask(image_rgb, masks2[0], scores2[0], "Multiple Points")
    cv2.imshow("Mask (Multiple Points)", mask_overlay2)
    
    print("   Press any key to continue...")
    cv2.waitKey(0)
    
    # 3. Bounding box prompt
    print("\n3. Bounding box prompt...")
    h, w = image_rgb.shape[:2]
    box = np.array([w//4, h//4, 3*w//4, 3*h//4])  # Center box
    
    masks3, scores3, logits3 = predictor.predict(
        box=box,
        multimask_output=True
    )
    
    print(f"   Generated {len(masks3)} masks with scores: {scores3}")
    
    # Show bounding box
    image_with_box = draw_box(image_rgb, box)
    image_with_box_bgr = cv2.cvtColor(image_with_box, cv2.COLOR_RGB2BGR)
    cv2.imshow("Image with Bounding Box", image_with_box_bgr)
    
    # Show best mask
    best_mask_idx3 = np.argmax(scores3)
    best_mask3 = masks3[best_mask_idx3]
    best_score3 = scores3[best_mask_idx3]
    
    mask_overlay3 = visualize_mask(image_rgb, best_mask3, best_score3, "Bounding Box")
    cv2.imshow("Best Mask (Bounding Box)", mask_overlay3)
    
    print(f"   Best mask score: {best_score3:.3f}")
    print("   Press any key to exit...")
    cv2.waitKey(0)
    
    # Clean up
    cv2.destroyAllWindows()
    
    print("\n✅ Demo completed successfully!")
    print("\n💡 Tips:")
    print("   - Try different images: cars.jpg, truck.jpg, groceries.jpg")
    print("   - Experiment with different point coordinates")
    print("   - Use bounding boxes for more precise control")
    print("   - Combine points and boxes for better results")


if __name__ == "__main__":
    main()
