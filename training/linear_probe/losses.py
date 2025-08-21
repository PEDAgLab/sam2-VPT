# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.
    
    Dice Loss = 1 - (2 * intersection) / (union)
    """
    
    def __init__(self, smooth: float = 1e-6, square_denominator: bool = False):
        """
        Initialize Dice Loss.
        
        Args:
            smooth: Smoothing factor to avoid division by zero
            square_denominator: Whether to square the denominator
        """
        super().__init__()
        self.smooth = smooth
        self.square_denominator = square_denominator
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute Dice Loss.
        
        Args:
            pred: Predicted logits [B, 1, H, W]
            target: Target masks [B, 1, H, W]
            
        Returns:
            Dice loss value
        """
        # Apply sigmoid to get probabilities
        pred = torch.sigmoid(pred)
        
        # Flatten tensors
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        # Compute intersection and union
        intersection = (pred_flat * target_flat).sum()
        
        if self.square_denominator:
            union = (pred_flat * pred_flat).sum() + (target_flat * target_flat).sum()
        else:
            union = pred_flat.sum() + target_flat.sum()
        
        # Compute Dice coefficient
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        return 1.0 - dice


class BCELoss(nn.Module):
    """
    Binary Cross Entropy Loss with sigmoid.
    """
    
    def __init__(self, reduction: str = 'mean'):
        """
        Initialize BCE Loss.
        
        Args:
            reduction: Reduction method ('mean', 'sum', 'none')
        """
        super().__init__()
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute BCE Loss.
        
        Args:
            pred: Predicted logits [B, 1, H, W]
            target: Target masks [B, 1, H, W]
            
        Returns:
            BCE loss value
        """
        return F.binary_cross_entropy_with_logits(
            pred, target, reduction=self.reduction
        )


class BinarySegmentationLoss(nn.Module):
    """
    Combined loss for binary segmentation.
    
    Combines BCE and Dice loss for better training stability.
    """
    
    def __init__(
        self,
        loss_type: str = "bce_dice",
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1e-6,
    ):
        """
        Initialize Binary Segmentation Loss.
        
        Args:
            loss_type: Type of loss ('bce', 'dice', 'bce_dice')
            bce_weight: Weight for BCE loss
            dice_weight: Weight for Dice loss
            smooth: Smoothing factor for Dice loss
        """
        super().__init__()
        self.loss_type = loss_type
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        
        # Initialize loss functions
        self.bce_loss = BCELoss()
        self.dice_loss = DiceLoss(smooth=smooth)
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute combined loss.
        
        Args:
            pred: Predicted logits [B, 1, H, W]
            target: Target masks [B, 1, H, W]
            
        Returns:
            Combined loss value
        """
        if self.loss_type == "bce":
            return self.bce_loss(pred, target)
        elif self.loss_type == "dice":
            return self.dice_loss(pred, target)
        elif self.loss_type == "bce_dice":
            bce_loss = self.bce_loss(pred, target)
            dice_loss = self.dice_loss(pred, target)
            return self.bce_weight * bce_loss + self.dice_weight * dice_loss
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")


class FocalLoss(nn.Module):
    """
    Focal Loss for binary segmentation.
    
    Helps with class imbalance by down-weighting easy examples.
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        """
        Initialize Focal Loss.
        
        Args:
            alpha: Weight for positive class
            gamma: Focusing parameter
            reduction: Reduction method
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute Focal Loss.
        
        Args:
            pred: Predicted logits [B, 1, H, W]
            target: Target masks [B, 1, H, W]
            
        Returns:
            Focal loss value
        """
        # Apply sigmoid
        pred_sigmoid = torch.sigmoid(pred)
        
        # Compute BCE loss
        bce_loss = F.binary_cross_entropy_with_logits(
            pred, target, reduction='none'
        )
        
        # Compute focal weight
        pt = pred_sigmoid * target + (1 - pred_sigmoid) * (1 - target)
        focal_weight = (1 - pt) ** self.gamma
        
        # Apply alpha weight
        alpha_weight = self.alpha * target + (1 - self.alpha) * (1 - target)
        
        # Compute focal loss
        focal_loss = alpha_weight * focal_weight * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def compute_dice_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    """
    Compute Dice score (not loss).
    
    Args:
        pred: Predicted probabilities [B, 1, H, W]
        target: Target masks [B, 1, H, W]
        smooth: Smoothing factor
        
    Returns:
        Dice score (higher is better)
    """
    # Flatten tensors
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    # Compute intersection and union
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()
    
    # Compute Dice score
    dice = (2.0 * intersection + smooth) / (union + smooth)
    
    return dice


def compute_iou_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    """
    Compute IoU score.
    
    Args:
        pred: Predicted probabilities [B, 1, H, W]
        target: Target masks [B, 1, H, W]
        smooth: Smoothing factor
        
    Returns:
        IoU score (higher is better)
    """
    # Flatten tensors
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    # Compute intersection and union
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    
    # Compute IoU score
    iou = (intersection + smooth) / (union + smooth)
    
    return iou
