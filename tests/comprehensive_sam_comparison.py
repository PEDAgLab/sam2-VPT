#!/usr/bin/env python3
"""
Comprehensive SAM2VPTDETRPredictor Comparison Test Script

This script tests and compares different SAM2VPTDETRPredictor configurations:
1. Base SAM2 (VPT disabled, auto prompt disabled)
2. SAM2 + VPT (VPT enabled, auto prompt disabled) 
3. SAM2 + VPT + DETRLight (VPT enabled, auto prompt enabled)

Usage:
    python tests/comprehensive_sam_comparison.py --mode [manual|auto|both] --image [path] --device [cuda|cpu]
    
Examples:
    # Test manual prompt mode
    python tests/comprehensive_sam_comparison.py --mode manual --image demo.jpg
    
    # Test auto prompt mode  
    python tests/comprehensive_sam_comparison.py --mode auto --image demo.jpg
    
    # Test both modes with custom image
    python tests/comprehensive_sam_comparison.py --mode both --image path/to/image.jpg
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import plotly.subplots as sp
from plotly.subplots import make_subplots

# Add sam2 to path
sys.path.append(str(Path(__file__).parent.parent))

from sam2.build_sam_vpt_detr import build_sam2_vpt_detr


class SAMComparison:
    """Class to manage and compare different SAM2VPTDETRPredictor configurations."""
    
    def __init__(self, device: str = "cuda", config_file: str = "sam2_hiera_s.yaml"):
        self.device = device
        self.config_file = config_file
        self.models = {}
        self.results = {}
        
        # Default DETR configuration
        self.detr_config = {
            'd_model': 256,
            'num_queries': 50,  # Reduced for faster inference
            'num_decoder_layers': 4,
            'num_prompt_tokens': 1,
            'aux_loss': False,
            'objectness_threshold': 0.3,
            'box_confidence_threshold': 0.5,
        }
        
    def load_models(self, mode: str = "both"):
        """Load SAM2VPTDETRPredictor with different configurations."""
        print("🔄 Loading SAM2VPTDETRPredictor models...")
        
        # Configuration combinations to test
        configs = [
            {
                'name': 'base',
                'vpt_enabled': False,
                'auto_prompt_mode': False,
                'description': 'Base SAM2 (no VPT, no DETRLight)'
            },
            {
                'name': 'vpt_only',
                'vpt_enabled': True,
                'auto_prompt_mode': False,
                'description': 'SAM2 + VPT (manual prompts only)'
            },
            {
                'name': 'vpt_detr',
                'vpt_enabled': True,
                'auto_prompt_mode': True,
                'description': 'SAM2 + VPT + DETRLight (auto prompts)'
            }
        ]
        
        # Filter configs based on mode
        if mode == "manual":
            configs = [c for c in configs if not c['auto_prompt_mode']]
        elif mode == "auto":
            configs = [c for c in configs if c['auto_prompt_mode']]
        
        for config in configs:
            try:
                print(f"   Loading {config['description']}...")
                model = build_sam2_vpt_detr(
                    config_file=self.config_file,
                    ckpt_path=None,
                    device=self.device,
                    mode="eval",
                    vpt_enabled=config['vpt_enabled'],
                    auto_prompt_mode=config['auto_prompt_mode'],
                    detr_head_config=self.detr_config if config['auto_prompt_mode'] else None,
                    use_yaml_config=False,
                )
                # Wrap base model with SAM2ImagePredictor for consistent API
                if not config['vpt_enabled'] and not config['auto_prompt_mode']:
                    from sam2.sam2_image_predictor import SAM2ImagePredictor
                    self.models[config['name']] = SAM2ImagePredictor(model)
                else:
                    self.models[config['name']] = model
                print(f"   ✅ {config['description']} loaded")
                
            except Exception as e:
                print(f"   ❌ Failed to load {config['description']}: {e}")
                self.models[config['name']] = None
                
        print(f"🎯 Loaded {len([m for m in self.models.values() if m is not None])}/{len(self.models)} models successfully")
        
    def load_and_preprocess_image(self, image_path: str) -> Tuple[torch.Tensor, np.ndarray]:
        """Load and preprocess image for SAM models."""
        if not os.path.exists(image_path):
            # Create a synthetic test image
            print(f"⚠️  Image {image_path} not found, creating synthetic test image")
            image_np = self._create_synthetic_image()
        else:
            print(f"📷 Loading image: {image_path}")
            image_pil = Image.open(image_path).convert("RGB")
            image_np = np.array(image_pil)
            
        # Preprocess for SAM (resize to exactly 1024x1024 for VPT models)
        image_pil = Image.fromarray(image_np).resize((1024, 1024), Image.LANCZOS)
        image_np_resized = np.array(image_pil)
            
        # Convert to tensor format (B, C, H, W) 
        image_tensor = torch.from_numpy(image_np_resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        image_tensor = image_tensor.to(self.device)
        
        return image_tensor, image_np
        
    def _create_synthetic_image(self) -> np.ndarray:
        """Create a synthetic test image with simple objects."""
        # Create a 512x512 RGB image with simple geometric shapes
        image = np.ones((512, 512, 3), dtype=np.uint8) * 240  # Light gray background
        
        # Add some simple objects
        # Red circle
        center = (150, 150)
        for i in range(512):
            for j in range(512):
                if (i - center[0])**2 + (j - center[1])**2 < 50**2:
                    image[i, j] = [200, 50, 50]  # Red
                    
        # Blue rectangle
        for i in range(350, 450):
            for j in range(200, 300):
                image[i, j] = [50, 50, 200]  # Blue
                
        # Green triangle
        for i in range(50, 150):
            for j in range(i):
                if 50 + i < 512 and 350 + j < 512:
                    image[50 + i, 350 + j] = [50, 200, 50]  # Green
                    
        return image
        
    def get_test_points(self, image_shape: Tuple[int, int]) -> List[Tuple[float, float]]:
        """Get test points for manual prompting."""
        h, w = image_shape[:2]
        
        # For manual mode, use a single point in the middle of the image
        test_points = [
            (0.5, 0.5),   # Center point
        ]
        
        # Convert to pixel coordinates and back to normalized for consistency
        pixel_points = [(int(x * w), int(y * h)) for x, y in test_points]
        normalized_points = [(x / w, y / h) for x, y in pixel_points]
        
        return normalized_points
        
    def test_manual_prompts(self, image_tensor: torch.Tensor, image_np: np.ndarray) -> Dict[str, Any]:
        """Test manual prompt mode for all applicable models."""
        print("\n🎯 Testing manual prompt mode...")
        
        results = {}
        test_points = self.get_test_points(image_np.shape)
        
        # Convert test points to model format (use 1024x1024 as reference since that's what models expect)
        model_size = 1024
        point_coords = torch.tensor([[[x * model_size, y * model_size] for x, y in test_points]], 
                                  dtype=torch.float32, device=self.device)
        point_labels = torch.ones((1, len(test_points)), dtype=torch.int32, device=self.device)
        
        # Test each model that supports manual prompts (not auto prompt mode)
        manual_models = [name for name, model in self.models.items() 
                        if model is not None and not getattr(model, 'auto_prompt_mode', False)]
        
        for model_name in manual_models:
            print(f"   🔍 Testing {model_name}...")
            try:
                model = self.models[model_name]
                
                # Ensure model is in manual mode
                if hasattr(model, 'set_mode'):
                    model.set_mode(auto_prompt_mode=False)
                
                start_time = time.time()
                
                with torch.no_grad():
                    # Handle different model APIs
                    if hasattr(model, 'set_image'):
                        # SAM2ImagePredictor API
                        model.set_image(image_tensor[0].permute(1, 2, 0).cpu().numpy() * 255)
                        masks, scores, logits = model.predict(
                            point_coords=point_coords[0].cpu().numpy(),
                            point_labels=point_labels[0].cpu().numpy(),
                            multimask_output=True
                        )
                        # Convert back to tensors
                        masks = torch.from_numpy(masks).to(self.device)
                        scores = torch.from_numpy(scores).to(self.device)
                        logits = torch.from_numpy(logits).to(self.device)
                    else:
                        # Direct model API
                        result = model(
                            image=image_tensor,
                            point_coords=point_coords,
                            point_labels=point_labels,
                            multimask_output=True,
                            return_logits=True,
                        )
                        
                        if isinstance(result, tuple) and len(result) >= 2:
                            masks, logits = result[:2]
                            scores = None
                        else:
                            masks = result
                            logits = None
                            scores = None
                
                inference_time = time.time() - start_time
                
                results[model_name] = {
                    'masks': masks,
                    'scores': scores,
                    'logits': logits,
                    'inference_time': inference_time,
                    'num_points': len(test_points),
                    'mask_shape': masks.shape if masks is not None else None,
                }
                
                print(f"   ✅ {model_name}: Generated {masks.shape if masks is not None else 0} masks in {inference_time:.3f}s")
                
            except Exception as e:
                import traceback
                print(f"   ❌ {model_name} failed: {e}")
                print(f"   📄 Traceback: {traceback.format_exc()}")
                results[model_name] = {'error': str(e)}
                
        return results
        
    def test_auto_prompts(self, image_tensor: torch.Tensor, image_np: np.ndarray) -> Dict[str, Any]:
        """Test auto prompt mode for DETRLight models."""
        print("\n🤖 Testing auto prompt mode...")
        
        results = {}
        
        # Test each model that supports auto prompts
        auto_models = [name for name, model in self.models.items() 
                      if model is not None and getattr(model, 'auto_prompt_mode', False)]
        
        for model_name in auto_models:
            print(f"   🔍 Testing {model_name}...")
            try:
                model = self.models[model_name]
                
                # Ensure model is in auto mode
                if hasattr(model, 'set_mode'):
                    model.set_mode(auto_prompt_mode=True)
                
                start_time = time.time()
                
                with torch.no_grad():
                    # Forward pass without prompts (auto mode)
                    result = model(
                        image=image_tensor,
                        multimask_output=True,
                        return_logits=True,
                    )
                    
                    if isinstance(result, tuple) and len(result) >= 2:
                        masks, logits = result[:2]
                        scores = None
                    else:
                        masks = result
                        logits = None
                        scores = None
                    
                    # Get DETR predictions for visualization
                    if hasattr(model, 'get_detr_predictions'):
                        detr_predictions = model.get_detr_predictions(image_tensor)
                    else:
                        detr_predictions = None
                
                inference_time = time.time() - start_time
                
                results[model_name] = {
                    'masks': masks,
                    'scores': scores,
                    'logits': logits,
                    'detr_predictions': detr_predictions,
                    'inference_time': inference_time,
                    'mask_shape': masks.shape if masks is not None else None,
                }
                
                print(f"   ✅ {model_name}: Generated {masks.shape if masks is not None else 0} masks in {inference_time:.3f}s")
                
            except Exception as e:
                import traceback
                print(f"   ❌ {model_name} failed: {e}")
                print(f"   📄 Traceback: {traceback.format_exc()}")
                results[model_name] = {'error': str(e)}
                
        return results
        
    def visualize_results(self, image_np: np.ndarray, manual_results: Dict[str, Any], 
                         auto_results: Dict[str, Any], save_viz: bool = True) -> None:
        """Visualize results using Plotly."""
        print("\n📊 Creating visualizations...")
        
        # Determine number of subplots needed
        num_manual = len([r for r in manual_results.values() if 'error' not in r])
        num_auto = len([r for r in auto_results.values() if 'error' not in r])
        total_plots = 1 + num_manual + num_auto  # +1 for original image
        
        if total_plots == 1:
            print("   ⚠️  No results to visualize")
            return
            
        # Create 2x2 grid layout
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Original Image'] + 
                          [f'{name} (Manual)' for name in manual_results.keys() if 'error' not in manual_results[name]] +
                          [f'{name} (Auto)' for name in auto_results.keys() if 'error' not in auto_results[name]],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Plot original image
        fig.add_trace(
            go.Image(z=image_np, name="Original"),
            row=1, col=1
        )
        
        plot_idx = 1
        
        # Plot manual results
        for name, result in manual_results.items():
            if 'error' in result:
                continue
                
            plot_idx += 1
            if plot_idx == 2:
                row, col = 1, 2  # Top right
            elif plot_idx == 3:
                row, col = 2, 1  # Bottom left
            elif plot_idx == 4:
                row, col = 2, 2  # Bottom right
            
            masks = result['masks']
            if masks is not None and masks.numel() > 0:
                # Take the best mask (first one for now)
                if masks.dim() == 4:  # (B, N, H, W)
                    mask = masks[0, 0].cpu().numpy()  # First batch, first mask
                elif masks.dim() == 3:  # (N, H, W)
                    mask = masks[0].cpu().numpy()  # First mask
                else:
                    mask = masks.cpu().numpy()
                
                # Resize mask to match image dimensions
                from PIL import Image
                mask_pil = Image.fromarray(mask.astype(np.float32))
                mask_resized = np.array(mask_pil.resize((image_np.shape[1], image_np.shape[0]), Image.NEAREST))
                
                # Create overlay
                overlay = image_np.copy()
                mask_colored = np.zeros_like(image_np)
                mask_colored[mask_resized > 0.5] = [255, 0, 0]  # Red overlay
                overlay = np.clip(overlay * 0.7 + mask_colored * 0.3, 0, 255).astype(np.uint8)
                
                # Add prompt point overlay (center point)
                h, w = image_np.shape[:2]
                center_x, center_y = w // 2, h // 2
                # Draw a small circle for the prompt point
                for i in range(max(0, center_y-3), min(h, center_y+4)):
                    for j in range(max(0, center_x-3), min(w, center_x+4)):
                        if (i - center_y)**2 + (j - center_x)**2 <= 9:  # 3x3 circle
                            overlay[i, j] = [255, 255, 0]  # Yellow point
                
                fig.add_trace(
                    go.Image(z=overlay, name=f"{name} (Manual)"),
                    row=row, col=col
                )
        
        # Plot auto results
        for name, result in auto_results.items():
            if 'error' in result:
                continue
                
            plot_idx += 1
            if plot_idx == 2:
                row, col = 1, 2  # Top right
            elif plot_idx == 3:
                row, col = 2, 1  # Bottom left
            elif plot_idx == 4:
                row, col = 2, 2  # Bottom right
            
            masks = result['masks']
            detr_predictions = result.get('detr_predictions')
            
            if masks is not None and masks.numel() > 0:
                # Take the best mask
                if masks.dim() == 4:  # (B, N, H, W)
                    mask = masks[0, 0].cpu().numpy()  # First batch, first mask
                elif masks.dim() == 3:  # (N, H, W)
                    mask = masks[0].cpu().numpy()  # First mask
                else:
                    mask = masks.cpu().numpy()
                
                # Resize mask to match image dimensions
                from PIL import Image
                mask_pil = Image.fromarray(mask.astype(np.float32))
                mask_resized = np.array(mask_pil.resize((image_np.shape[1], image_np.shape[0]), Image.NEAREST))
                
                # Create overlay
                overlay = image_np.copy()
                mask_colored = np.zeros_like(image_np)
                mask_colored[mask_resized > 0.5] = [0, 255, 0]  # Green overlay for auto
                overlay = np.clip(overlay * 0.7 + mask_colored * 0.3, 0, 255).astype(np.uint8)
                
                # Add bounding boxes if available
                if detr_predictions and 'boxes' in detr_predictions:
                    boxes = detr_predictions['boxes']
                    if boxes is not None and boxes.numel() > 0:
                        # Convert boxes to image coordinates and add to overlay
                        # This is a simplified version - you might want to add actual box drawing
                        pass
                
                fig.add_trace(
                    go.Image(z=overlay, name=f"{name} (Auto)"),
                    row=row, col=col
                )
        
        # Update layout with doubled size
        fig.update_layout(
            title="SAM2VPTDETRPredictor Comparison Results",
            width=1800,  # 900 * 2 = 1800
            height=1800,  # 900 * 2 = 1800
            showlegend=False
        )
        
        # Save and show
        if save_viz:
            fig.write_html("sam_comparison_results.html")
            print("   💾 Saved visualization as HTML")
        
        # Show in browser
        fig.show(renderer='browser')
        
    def print_summary(self, manual_results: Dict[str, Any], auto_results: Dict[str, Any]) -> None:
        """Print a summary of the comparison results."""
        print("\n" + "="*70)
        print("📊 COMPARISON SUMMARY")
        print("="*70)
        
        if manual_results:
            print("\n🎯 Manual Prompt Mode:")
            for name, result in manual_results.items():
                if 'error' in result:
                    print(f"   ❌ {name}: {result['error']}")
                else:
                    inference_time = result['inference_time'] * 1000  # Convert to ms
                    mask_shape = result['mask_shape']
                    num_points = result.get('num_points', 0)
                    print(f"   ✅ {name}: {num_points} points → {mask_shape} masks ({inference_time:.1f}ms)")
        
        if auto_results:
            print("\n🤖 Auto Prompt Mode:")
            for name, result in auto_results.items():
                if 'error' in result:
                    print(f"   ❌ {name}: {result['error']}")
                else:
                    inference_time = result['inference_time'] * 1000  # Convert to ms
                    mask_shape = result['mask_shape']
                    print(f"   ✅ {name}: {mask_shape} masks ({inference_time:.1f}ms)")
        
        # Summary of loaded models
        loaded_models = [name for name, model in self.models.items() if model is not None]
        print(f"\n📋 Models Loaded: {len(loaded_models)}/{len(self.models)}")
        for name in self.models.keys():
            status = "✅ Loaded" if self.models[name] is not None else "❌ Failed"
            print(f"   {name}: {status}")
        
        print("="*70)
        print("✨ Comparison completed!")
        
    def run_comparison(self, mode: str = "both", image_path: str = "demo_image.jpg", 
                      save_viz: bool = True, show_viz: bool = True) -> None:
        """Run the complete comparison."""
        print("🚀 SAM2VPTDETRPredictor Comprehensive Comparison Test")
        print("="*50)
        print(f"Mode: {mode}")
        print(f"Device: {self.device}")
        print(f"Config: {self.config_file}")
        print(f"Image: {image_path}")
        
        # Load models
        self.load_models(mode)
        
        # Load and preprocess image
        image_tensor, image_np = self.load_and_preprocess_image(image_path)
        
        # Run tests
        manual_results = {}
        auto_results = {}
        
        if mode in ["manual", "both"]:
            manual_results = self.test_manual_prompts(image_tensor, image_np)
            
        if mode in ["auto", "both"]:
            auto_results = self.test_auto_prompts(image_tensor, image_np)
        
        # Print summary
        self.print_summary(manual_results, auto_results)
        
        # Visualize results
        if show_viz and (manual_results or auto_results):
            self.visualize_results(image_np, manual_results, auto_results, save_viz)


def main():
    parser = argparse.ArgumentParser(description="Comprehensive SAM2VPTDETRPredictor Comparison")
    parser.add_argument("--mode", choices=["manual", "auto", "both"], default="both",
                       help="Test mode: manual prompts, auto prompts, or both")
    parser.add_argument("--image", type=str, default="demo_image.jpg",
                       help="Path to input image (will create synthetic if not found)")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"],
                       help="Device to run models on")
    parser.add_argument("--config", type=str, default="sam2_hiera_s.yaml",
                       help="SAM2 configuration file")
    parser.add_argument("--save-viz", action="store_true", default=True,
                       help="Save visualization results")
    parser.add_argument("--no-viz", action="store_true",
                       help="Disable visualization")
    
    args = parser.parse_args()
    
    # Create comparison object
    comparison = SAMComparison(device=args.device, config_file=args.config)
    
    # Run comparison
    comparison.run_comparison(
        mode=args.mode,
        image_path=args.image,
        save_viz=args.save_viz,
        show_viz=not args.no_viz
    )


if __name__ == "__main__":
    main()
