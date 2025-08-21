# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from sam2.modeling.backbones.hiera_vpt import HieraVPT
from sam2.modeling.backbones.image_encoder import ImageEncoder


class LinearProbeHead(nn.Module):
    """
    Simple linear probe head for single-class segmentation.
    
    This head takes the backbone features and applies a 1x1 convolution
    followed by bilinear interpolation to the original image resolution.
    """
    
    def __init__(self, input_dim: int = 256, output_dim: int = 1):
        """
        Initialize the linear probe head.
        
        Args:
            input_dim: Input feature dimension (default: 256 for SAM2)
            output_dim: Output dimension (default: 1 for binary segmentation)
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Simple 1x1 convolution for classification
        self.classifier = nn.Conv2d(input_dim, output_dim, kernel_size=1, bias=True)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize the classifier weights."""
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.constant_(self.classifier.bias, 0)
    
    def forward(self, features: torch.Tensor, target_size: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        """
        Forward pass through the linear probe head.
        
        Args:
            features: Input features of shape [B, C, H, W] (e.g., [B, 256, 64, 64])
            target_size: Target output size (H, W). If None, uses input size.
            
        Returns:
            Segmentation logits of shape [B, output_dim, H, W]
        """
        # Apply 1x1 convolution
        logits = self.classifier(features)  # [B, output_dim, H, W]
        
        # Upsample to target size using bilinear interpolation
        if target_size is not None:
            logits = F.interpolate(
                logits, 
                size=target_size, 
                mode='bilinear', 
                align_corners=False
            )
        
        return logits


class SAM2LinearProbe(nn.Module):
    """
    SAM2 Linear Probe for single-class segmentation.
    
    This model uses the same VPT-enabled backbone as SAM2 but replaces
    the complex mask decoder with a simple linear probe head.
    """
    
    def __init__(
        self,
        backbone_config: dict,
        head_config: dict = None,
        freeze_backbone: bool = True,
        vpt_enabled: bool = True,
        vpt_num_tokens: int = 16,
    ):
        """
        Initialize the SAM2 Linear Probe.
        
        Args:
            backbone_config: Configuration for the HieraVPT backbone
            head_config: Configuration for the linear probe head
            freeze_backbone: Whether to freeze backbone parameters
            vpt_enabled: Whether to enable VPT in the backbone
            vpt_num_tokens: Number of VPT tokens per block
        """
        super().__init__()
        
        # Default backbone configuration
        default_backbone_config = {
            'embed_dim': 112,
            'num_heads': 2,
            'stages': (2, 3, 16, 3),
            'dim_mul': 2.0,
            'head_mul': 2.0,
            'window_pos_embed_bkg_spatial_size': (14, 14),
            'window_spec': (8, 4, 14, 7),
            'global_att_blocks': (12, 16, 20),
            'return_interm_layers': True,
        }
        backbone_config = {**default_backbone_config, **backbone_config}
        
        # Default head configuration
        default_head_config = {
            'input_dim': 896,  # SAM2 feature dimension (last level)
            'output_dim': 1,   # Binary segmentation
        }
        head_config = {**default_head_config, **(head_config or {})}
        
        # Create the backbone (same as SAM2)
        self.backbone = HieraVPT(
            **backbone_config,
            vpt_enabled=vpt_enabled,
            vpt_num_tokens=vpt_num_tokens,
        )
        
        # Create the linear probe head
        self.head = LinearProbeHead(**head_config)
        
        # Freeze backbone if requested
        if freeze_backbone:
            self._freeze_backbone()
        
        # Store configuration
        self.vpt_enabled = vpt_enabled
        self.vpt_num_tokens = vpt_num_tokens
        self.freeze_backbone = freeze_backbone
    
    def _freeze_backbone(self):
        """Freeze all backbone parameters except VPT parameters."""
        # Get VPT parameters to exclude them from freezing
        vpt_params = set()
        if hasattr(self.backbone, 'vpt_parameters'):
            vpt_params = set(self.backbone.vpt_parameters())
        
        # Freeze all backbone parameters except VPT parameters
        for param in self.backbone.parameters():
            if param not in vpt_params:
                param.requires_grad = False
        
        # Ensure VPT parameters remain trainable
        for param in vpt_params:
            param.requires_grad = True
            
        print("✅ Backbone parameters frozen (VPT parameters remain trainable)")
    
    def _unfreeze_backbone(self):
        """Unfreeze backbone parameters (for fine-tuning)."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("✅ Backbone parameters unfrozen")
    
    def freeze_vpt_parameters(self):
        """Freeze VPT parameters (keep only head trainable)."""
        if hasattr(self.backbone, 'vpt_parameters'):
            for param in self.backbone.vpt_parameters():
                param.requires_grad = False
        print("✅ VPT parameters frozen")
    
    def unfreeze_vpt_parameters(self):
        """Unfreeze VPT parameters (for VPT fine-tuning)."""
        if hasattr(self.backbone, 'vpt_parameters'):
            for param in self.backbone.vpt_parameters():
                param.requires_grad = True
        print("✅ VPT parameters unfrozen")
    
    def get_trainable_parameters(self):
        """Get trainable parameters (head + optionally VPT)."""
        trainable_params = []
        
        # Head parameters are always trainable
        trainable_params.extend(self.head.parameters())
        
        # VPT parameters if enabled and unfrozen
        if self.vpt_enabled and hasattr(self.backbone, 'vpt_parameters'):
            for param in self.backbone.vpt_parameters():
                if param.requires_grad:
                    trainable_params.append(param)
        
        return trainable_params
    
    def forward(
        self, 
        x: torch.Tensor, 
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Forward pass through the linear probe.
        
        Args:
            x: Input image tensor of shape [B, 3, H, W]
            target_size: Target output size (H, W). If None, uses input size.
            
        Returns:
            Segmentation logits of shape [B, 1, H, W]
        """
        # Get target size from input if not provided
        if target_size is None:
            target_size = (x.shape[2], x.shape[3])
        
        # Forward through backbone
        # SAM2 backbone expects [B, 3, H, W] and returns list of features
        backbone_features = self.backbone(x)
        
        # Use the highest resolution features (last in the list)
        # SAM2 returns features in order: [low_res, ..., high_res]
        features = backbone_features[-1]  # Shape: [B, 896, H//32, W//32]
        
        # Forward through head
        logits = self.head(features, target_size=target_size)
        
        return logits
    
    def predict(
        self, 
        x: torch.Tensor, 
        threshold: float = 0.5,
        target_size: Optional[Tuple[int, int]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict binary segmentation masks.
        
        Args:
            x: Input image tensor of shape [B, 3, H, W]
            threshold: Threshold for binary segmentation
            target_size: Target output size (H, W). If None, uses input size.
            
        Returns:
            Tuple of (logits, masks) where:
            - logits: Raw logits of shape [B, 1, H, W]
            - masks: Binary masks of shape [B, 1, H, W]
        """
        # Get logits
        logits = self.forward(x, target_size=target_size)
        
        # Apply sigmoid and threshold for binary masks
        probs = torch.sigmoid(logits)
        masks = (probs > threshold).float()
        
        return logits, masks
    
    def get_model_info(self) -> dict:
        """Get information about the model configuration."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.get_trainable_parameters())
        
        info = {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'frozen_parameters': total_params - trainable_params,
            'vpt_enabled': self.vpt_enabled,
            'vpt_num_tokens': self.vpt_num_tokens,
            'freeze_backbone': self.freeze_backbone,
            'head_input_dim': self.head.input_dim,
            'head_output_dim': self.head.output_dim,
        }
        
        return info


def build_sam2_linear_probe(
    backbone_config: dict = None,
    head_config: dict = None,
    freeze_backbone: bool = True,
    vpt_enabled: bool = True,
    vpt_num_tokens: int = 16,
    device: str = 'cuda'
) -> SAM2LinearProbe:
    """
    Build a SAM2 Linear Probe model.
    
    Args:
        backbone_config: Configuration for the backbone
        head_config: Configuration for the head
        freeze_backbone: Whether to freeze backbone parameters
        vpt_enabled: Whether to enable VPT
        vpt_num_tokens: Number of VPT tokens
        device: Device to place the model on
        
    Returns:
        Configured SAM2LinearProbe model
    """
    model = SAM2LinearProbe(
        backbone_config=backbone_config or {},
        head_config=head_config or {},
        freeze_backbone=freeze_backbone,
        vpt_enabled=vpt_enabled,
        vpt_num_tokens=vpt_num_tokens,
    )
    
    model = model.to(device)
    model.eval()
    
    # Print model info
    info = model.get_model_info()
    print("🤖 SAM2 Linear Probe Model Info:")
    print(f"   Total parameters: {info['total_parameters']:,}")
    print(f"   Trainable parameters: {info['trainable_parameters']:,}")
    print(f"   VPT enabled: {info['vpt_enabled']}")
    print(f"   VPT tokens: {info['vpt_num_tokens']}")
    print(f"   Backbone frozen: {info['freeze_backbone']}")
    
    return model
