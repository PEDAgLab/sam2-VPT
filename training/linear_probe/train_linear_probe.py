# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional
import torchvision.utils as vutils

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from omegaconf import OmegaConf

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from sam2.modeling.linear_probe import build_sam2_linear_probe
from training.linear_probe.vivid5k_dataset import ViViD5kDataset
from training.linear_probe.losses import BinarySegmentationLoss, compute_dice_score, compute_iou_score


class LinearProbeTrainer:
    """
    Trainer for SAM2 Linear Probe on ViViD-5k dataset.
    """
    
    def __init__(self, config_path: str):
        """
        Initialize the trainer.
        
        Args:
            config_path: Path to the configuration file
        """
        self.config = OmegaConf.load(config_path)
        self.device = torch.device(self.config.device)
        
        # Setup logging
        self._setup_logging()
        
        # Initialize model, datasets, and training components
        self._setup_model()
        self._setup_datasets()
        self._setup_training_components()
        
        # Training state
        self.current_epoch = 0
        self.best_metric = 0.0
        self.train_losses = []
        self.val_metrics = []
        
        logger.info("✅ Linear Probe Trainer initialized successfully")
    
    def _setup_logging(self):
        """Setup logging configuration."""
        global logger
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        logger = logging.getLogger(__name__)
        
        # Create log directory
        log_dir = Path(self.config.logging.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup tensorboard
        if self.config.logging.tensorboard:
            self.writer = SummaryWriter(log_dir)
        else:
            self.writer = None
    
    def _setup_model(self):
        """Setup the SAM2 Linear Probe model."""
        logger.info("🔧 Setting up model...")
        
        # Build model
        self.model = build_sam2_linear_probe(
            backbone_config=self.config.model.backbone_config,
            head_config=self.config.model.head_config,
            freeze_backbone=self.config.model.freeze_backbone,
            vpt_enabled=self.config.model.vpt_enabled,
            vpt_num_tokens=self.config.model.vpt_num_tokens,
            device=self.device
        )
        
        # Move to device
        self.model = self.model.to(self.device)
        
        # Setup VPT training if enabled
        if self.config.model.train_vpt and self.config.model.vpt_enabled:
            self.model.unfreeze_vpt_parameters()
            logger.info("✅ VPT parameters unfrozen for training")
        else:
            self.model.freeze_vpt_parameters()
            logger.info("✅ VPT parameters frozen")
        
        # Print model info
        model_info = self.model.get_model_info()
        logger.info(f"Model parameters: {model_info['total_parameters']:,}")
        logger.info(f"Trainable parameters: {model_info['trainable_parameters']:,}")
        logger.info(f"VPT enabled: {model_info['vpt_enabled']}")
        logger.info(f"VPT tokens: {model_info['vpt_num_tokens']}")
    
    def _setup_datasets(self):
        """Setup training and validation datasets."""
        logger.info("📊 Setting up datasets...")
        
        # Training dataset
        self.train_dataset = ViViD5kDataset(
            annotation_path=self.config.dataset.annotation_path,
            image_dir=self.config.dataset.image_dir,
            split=self.config.dataset.split,
            image_size=self.config.dataset.image_size,
            max_objects_per_image=self.config.dataset.max_objects_per_image,
        )
        
        # Validation dataset
        self.val_dataset = ViViD5kDataset(
            annotation_path=self.config.val_dataset.annotation_path,
            image_dir=self.config.val_dataset.image_dir,
            split=self.config.val_dataset.split,
            image_size=self.config.val_dataset.image_size,
            max_objects_per_image=self.config.val_dataset.max_objects_per_image,
        )
        
        # Data loaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.dataloader.batch_size,
            shuffle=self.config.dataloader.shuffle,
            num_workers=self.config.dataloader.num_workers,
            pin_memory=self.config.dataloader.pin_memory,
            drop_last=self.config.dataloader.drop_last,
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config.val_dataloader.batch_size,
            shuffle=self.config.val_dataloader.shuffle,
            num_workers=self.config.val_dataloader.num_workers,
            pin_memory=self.config.val_dataloader.pin_memory,
            drop_last=self.config.val_dataloader.drop_last,
        )
        
        logger.info(f"Training samples: {len(self.train_dataset)}")
        logger.info(f"Validation samples: {len(self.val_dataset)}")
    
    def _setup_training_components(self):
        """Setup optimizer, scheduler, and loss function."""
        logger.info("⚙️ Setting up training components...")
        
        # Loss function
        self.criterion = BinarySegmentationLoss(
            loss_type=self.config.loss.loss_type,
            bce_weight=self.config.loss.bce_weight,
            dice_weight=self.config.loss.dice_weight,
        )
        
        # Setup optimizer with different learning rates for VPT and head
        if self.config.model.train_vpt and self.config.model.vpt_enabled:
            # Separate parameter groups for different learning rates
            head_params = list(self.model.head.parameters())
            vpt_params = list(self.model.backbone.vpt_parameters())
            
            # Apply learning rate multiplier to VPT parameters
            vpt_lr = self.config.optimizer.lr * self.config.model.vpt_lr_multiplier
            
            param_groups = [
                {'params': head_params, 'lr': self.config.optimizer.lr},
                {'params': vpt_params, 'lr': vpt_lr}
            ]
            
            logger.info(f"Using separate learning rates:")
            logger.info(f"  Head LR: {self.config.optimizer.lr}")
            logger.info(f"  VPT LR: {vpt_lr} (multiplier: {self.config.model.vpt_lr_multiplier})")
            
            self.optimizer = torch.optim.AdamW(
                param_groups,
                weight_decay=self.config.optimizer.weight_decay,
                betas=tuple(self.config.optimizer.betas),
            )
        else:
            # Standard optimizer for head-only training
            trainable_params = self.model.get_trainable_parameters()
            self.optimizer = torch.optim.AdamW(
                trainable_params,
                lr=self.config.optimizer.lr,
                weight_decay=self.config.optimizer.weight_decay,
                betas=tuple(self.config.optimizer.betas),
            )
        
        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.scheduler.T_max,
            eta_min=self.config.scheduler.eta_min,
        )
        
        # Mixed precision
        self.scaler = torch.cuda.amp.GradScaler() if self.config.use_amp else None
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move data to device
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # Forward pass with mixed precision
            if self.config.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)
                
                # Backward pass
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Store last batch for image logging
            self._last_train_batch = (images, masks, outputs)
            
            # Update statistics
            total_loss += loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'avg_loss': f"{total_loss / (batch_idx + 1):.4f}"
            })
            
            # Log to tensorboard (every N batches, not every batch)
            if self.writer and batch_idx % self.config.training.log_freq == 0:  # Use YAML config
                step = self.current_epoch * num_batches + batch_idx
                self.writer.add_scalar('train/loss', loss.item(), step)
                self.writer.add_scalar('train/lr', self.optimizer.param_groups[0]['lr'], step)
        
        avg_loss = total_loss / num_batches
        return {'train_loss': avg_loss}
    
    def validate_epoch(self) -> Dict[str, float]:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        total_dice = 0.0
        total_iou = 0.0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            progress_bar = tqdm(self.val_loader, desc="Validation")
            
            for batch_idx, batch in enumerate(progress_bar):
                # Move data to device
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                
                # Forward pass
                if self.config.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(images)
                        loss = self.criterion(outputs, masks)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)
                
                # Compute metrics
                probs = torch.sigmoid(outputs)
                dice_score = compute_dice_score(probs, masks)
                iou_score = compute_iou_score(probs, masks)
                
                # Update statistics
                total_loss += loss.item()
                total_dice += dice_score.item()
                total_iou += iou_score.item()
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'dice': f"{dice_score.item():.4f}",
                    'iou': f"{iou_score.item():.4f}"
                })
                
                # Log images to TensorBoard (only for first batch to avoid spam)
                if self.writer and batch_idx == 0:
                    image_grid = self._create_image_grid(images, masks, outputs)
                    self.writer.add_image('validation/predictions', image_grid, self.current_epoch)
                    
                    # Also log individual components for better analysis
                    self.writer.add_image('validation/original_images', 
                                        vutils.make_grid(images[:4], nrow=2, padding=4, normalize=True), self.current_epoch)
                    self.writer.add_image('validation/ground_truth', 
                                        vutils.make_grid(masks[:4], nrow=2, padding=4, normalize=True), self.current_epoch)
                    self.writer.add_image('validation/predictions_raw', 
                                        vutils.make_grid(torch.sigmoid(outputs[:4]), nrow=2, padding=4, normalize=True), self.current_epoch)
        
        # Compute averages
        avg_loss = total_loss / num_batches
        avg_dice = total_dice / num_batches
        avg_iou = total_iou / num_batches
        
        return {
            'val_loss': avg_loss,
            'val_dice_score': avg_dice,
            'val_iou_score': avg_iou,
        }
    
    def _create_image_grid(self, images: torch.Tensor, masks: torch.Tensor, outputs: torch.Tensor, max_images: int = 4) -> torch.Tensor:
        """
        Create a clear grid of images for TensorBoard visualization.
        
        Args:
            images: Input images [B, C, H, W]
            masks: Ground truth masks [B, 1, H, W]
            outputs: Model predictions [B, 1, H, W]
            max_images: Maximum number of images to show
            
        Returns:
            Grid tensor for TensorBoard
        """
        # Limit number of images for better visibility
        num_images = min(images.shape[0], max_images)
        
        # Denormalize images (reverse ImageNet normalization)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(images.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(images.device)
        denorm_images = images[:num_images] * std + mean
        denorm_images = torch.clamp(denorm_images, 0, 1)
        
        # Get predictions
        probs = torch.sigmoid(outputs[:num_images])
        pred_masks = (probs > 0.5).float()
        
        # Get ground truth masks
        gt_masks = masks[:num_images]
        
        # Create colored overlays for better visibility
        # Green for ground truth, Red for predictions
        gt_overlay = torch.zeros_like(denorm_images)
        gt_overlay[:, 1, :, :] = gt_masks.squeeze(1)  # Green channel for GT
        
        pred_overlay = torch.zeros_like(denorm_images)
        pred_overlay[:, 0, :, :] = pred_masks.squeeze(1)  # Red channel for predictions
        
        # Create probability heatmap (blue channel)
        prob_overlay = torch.zeros_like(denorm_images)
        prob_overlay[:, 2, :, :] = probs.squeeze(1)  # Blue channel for probabilities
        
        # Create visualization rows
        # Row 1: Original images
        # Row 2: Original + Ground Truth overlay (green)
        # Row 3: Original + Predictions overlay (red)
        # Row 4: Original + Probability heatmap (blue)
        
        # Blend overlays with original images
        alpha = 0.7
        gt_blended = denorm_images * (1 - alpha) + gt_overlay * alpha
        pred_blended = denorm_images * (1 - alpha) + pred_overlay * alpha
        prob_blended = denorm_images * (1 - alpha) + prob_overlay * alpha
        
        # Stack all images
        all_images = torch.cat([
            denorm_images,      # Original images
            gt_blended,         # GT overlay
            pred_blended,       # Prediction overlay
            prob_blended        # Probability heatmap
        ], dim=0)
        
        # Create grid with better spacing
        grid = vutils.make_grid(all_images, nrow=num_images, padding=4, normalize=False)
        
        return grid
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint_dir = Path(self.config.training.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Prepare checkpoint data
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_metric': self.best_metric,
            'config': self.config,
        }
        
        # Save regular checkpoint
        if not self.config.training.save_best_only or not is_best:
            checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{self.current_epoch}.pth"
            torch.save(checkpoint, checkpoint_path)
            logger.info(f"💾 Saved checkpoint: {checkpoint_path}")
        
        # Save best checkpoint
        if is_best:
            best_path = checkpoint_dir / "best_checkpoint.pth"
            torch.save(checkpoint, best_path)
            logger.info(f"🏆 Saved best checkpoint: {best_path}")
        
        # Save VPT weights separately if enabled
        if (self.config.training.save_vpt_separately and 
            self.config.model.train_vpt and 
            self.config.model.vpt_enabled):
            self.save_vpt_weights(is_best)
    
    def save_vpt_weights(self, is_best: bool = False):
        """Save VPT weights separately."""
        vpt_dir = Path(self.config.training.vpt_checkpoint_dir)
        vpt_dir.mkdir(parents=True, exist_ok=True)
        
        # Save VPT weights using the backbone's method
        if is_best:
            vpt_path = vpt_dir / "best_vpt_weights.pth"
        else:
            vpt_path = vpt_dir / f"vpt_weights_epoch_{self.current_epoch}.pth"
        
        # Add training metadata
        extra_meta = {
            'epoch': self.current_epoch,
            'best_metric': self.best_metric,
            'train_vpt': self.config.model.train_vpt,
            'vpt_lr_multiplier': self.config.model.vpt_lr_multiplier,
        }
        
        self.model.backbone.save_vpt_weights(str(vpt_path), extra_meta)
        logger.info(f"🔧 Saved VPT weights: {vpt_path}")
    
    def load_vpt_weights(self, vpt_checkpoint_path: str):
        """Load VPT weights from checkpoint."""
        if not self.config.model.vpt_enabled:
            logger.warning("VPT is not enabled, skipping VPT weights loading")
            return
        
        try:
            self.model.backbone.load_vpt_weights(vpt_checkpoint_path)
            logger.info(f"🔧 Loaded VPT weights from: {vpt_checkpoint_path}")
        except Exception as e:
            logger.error(f"Failed to load VPT weights: {e}")
            raise
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_metric = checkpoint['best_metric']
        
        logger.info(f"📂 Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self):
        """Main training loop."""
        logger.info("🚀 Starting training...")
        
        for epoch in range(self.current_epoch, self.config.training.num_epochs):
            self.current_epoch = epoch
            
            # Training phase
            train_metrics = self.train_epoch()
            
            # Validation phase
            if (epoch + 1) % self.config.training.val_freq == 0:
                val_metrics = self.validate_epoch()
                
                # Log metrics
                logger.info(
                    f"Epoch {epoch + 1}/{self.config.training.num_epochs} - "
                    f"Train Loss: {train_metrics['train_loss']:.4f} - "
                    f"Val Loss: {val_metrics['val_loss']:.4f} - "
                    f"Val Dice: {val_metrics['val_dice_score']:.4f} - "
                    f"Val IoU: {val_metrics['val_iou_score']:.4f}"
                )
                
                # Log to tensorboard
                if self.writer:
                    for key, value in {**train_metrics, **val_metrics}.items():
                        self.writer.add_scalar(key, value, epoch)
                    
                                    # Log training images every epoch (get a sample from training data)
                if hasattr(self, '_last_train_batch'):
                    images, masks, outputs = self._last_train_batch
                    image_grid = self._create_image_grid(images, masks, outputs)
                    self.writer.add_image('training/predictions', image_grid, epoch)
                    
                    # Also log individual components for better analysis
                    self.writer.add_image('training/original_images', 
                                        vutils.make_grid(images[:4], nrow=2, padding=4, normalize=True), epoch)
                    self.writer.add_image('training/ground_truth', 
                                        vutils.make_grid(masks[:4], nrow=2, padding=4, normalize=True), epoch)
                    self.writer.add_image('training/predictions_raw', 
                                        vutils.make_grid(torch.sigmoid(outputs[:4]), nrow=2, padding=4, normalize=True), epoch)
                
                # Check if best model
                current_metric = val_metrics[self.config.training.best_metric]
                is_best = current_metric > self.best_metric
                
                if is_best:
                    self.best_metric = current_metric
                    logger.info(f"🎉 New best {self.config.training.best_metric}: {current_metric:.4f}")
            
            # Update scheduler
            self.scheduler.step()
            
            # Save checkpoint
            if (epoch + 1) % self.config.training.save_freq == 0:
                self.save_checkpoint(is_best=is_best if 'is_best' in locals() else False)
        
        logger.info("✅ Training completed!")
        
        # Save final checkpoint
        self.save_checkpoint()
        
        if self.writer:
            self.writer.close()


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Train SAM2 Linear Probe")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/linear_probe_vivid5k.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--checkpoint", 
        type=str, 
        default=None,
        help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--vpt-checkpoint", 
        type=str, 
        default=None,
        help="Path to VPT weights checkpoint to load"
    )
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = LinearProbeTrainer(args.config)
    
    # Load VPT weights if provided
    if args.vpt_checkpoint:
        trainer.load_vpt_weights(args.vpt_checkpoint)
    
    # Load checkpoint if provided
    if args.checkpoint:
        trainer.load_checkpoint(args.checkpoint)
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
