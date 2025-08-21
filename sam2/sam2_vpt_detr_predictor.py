# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from sam2.modeling.sam2_base import SAM2Base
from sam2.modeling.sam.prompt_encoder import PromptEncoder
from sam2.modeling.sam.mask_decoder import MaskDecoder
from sam2.modeling.sam.detr_lite_prompt_head import DETRLitePromptHead


class SAM2VPTDETRPredictor(SAM2Base):
    """
    SAM2 predictor with VPT backbone and DETRLight prompt generation.
    
    This model can operate in two modes:
    1. Manual mode: Uses traditional prompt encoder for user-provided prompts
    2. Auto mode: Uses DETRLight to automatically generate prompts from image features
    
    Key features:
    - VPT-enabled backbone (can be enabled/disabled)
    - DETRLight head for automatic prompt generation
    - Traditional prompt encoder for manual prompts
    - Mode switching between manual and auto prompt generation
    """
    
    def __init__(
        self,
        image_encoder: nn.Module,
        memory_attention: nn.Module,
        memory_encoder: nn.Module,
        detr_head: Optional[DETRLitePromptHead] = None,
        vpt_enabled: bool = False,
        auto_prompt_mode: bool = False,
        detr_config: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        super().__init__(
            image_encoder=image_encoder,
            memory_attention=memory_attention,
            memory_encoder=memory_encoder,
            **kwargs,
        )
        
        # DETRLight head for automatic prompt generation (optional)
        self.detr_head = detr_head if detr_head is not None else None
        
        # Mode configuration
        self.vpt_enabled = vpt_enabled
        self.auto_prompt_mode = auto_prompt_mode
        
        # Store configuration for mode switching
        self._config = {
            'vpt_enabled': vpt_enabled,
            'auto_prompt_mode': auto_prompt_mode,
        }
        
        # Apply DETRLight configuration if provided
        if detr_config is not None and self.detr_head is not None:
            self.detr_head.set_config(**detr_config)
    
    def set_mode(self, auto_prompt_mode: bool = None, vpt_enabled: bool = None):
        """
        Set the operating mode of the model.
        
        Args:
            auto_prompt_mode: If True, use DETRLight for automatic prompt generation.
                             If False, use traditional prompt encoder for manual prompts.
            vpt_enabled: If True, enable VPT in the backbone. If False, disable VPT.
        """
        if auto_prompt_mode is not None:
            self.auto_prompt_mode = auto_prompt_mode
            self._config['auto_prompt_mode'] = auto_prompt_mode
        
        if vpt_enabled is not None:
            self.vpt_enabled = vpt_enabled
            self._config['vpt_enabled'] = vpt_enabled
            
            # Enable/disable VPT in the backbone if it supports it
            if hasattr(self.image_encoder, 'trunk') and hasattr(self.image_encoder.trunk, 'enable_vpt'):
                if vpt_enabled:
                    self.image_encoder.trunk.enable_vpt()
                else:
                    self.image_encoder.trunk.disable_vpt()
    
    def get_mode_config(self) -> Dict[str, Any]:
        """Get current mode configuration."""
        config = self._config.copy()
        if self.detr_head is not None:
            config['detr_config'] = self.detr_head.get_config()
        return config
    
    def get_detr_config(self) -> Optional[Dict[str, Any]]:
        """Get DETRLight configuration."""
        if self.detr_head is not None:
            return self.detr_head.get_config()
        return None
    
    def set_detr_config(self, **kwargs):
        """Set DETRLight configuration parameters."""
        if self.detr_head is not None:
            self.detr_head.set_config(**kwargs)
        else:
            raise RuntimeError("DETRLight head is not available.")
    
    def forward_auto_prompt(
        self,
        image: torch.Tensor,
        multimask_output: bool = True,
        return_logits: bool = False,
        **kwargs,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass in auto prompt mode using DETRLight.
        
        Args:
            image: Input image tensor (B, 3, H, W)
            multimask_output: Whether to return multiple masks
            return_logits: Whether to return mask logits
            
        Returns:
            masks: Predicted masks
            logits: Mask logits (if return_logits=True)
        """
        if self.detr_head is None:
            raise RuntimeError("DETRLight head is not available. Cannot use auto prompt mode.")
        
        # Get image embeddings from backbone
        image_embeddings = self.image_encoder(image)
        
        # Handle the dict output from SAM2 image encoder
        if isinstance(image_embeddings, dict):
            # SAM2 image encoder returns a dict with 'backbone_fpn' key
            if 'backbone_fpn' in image_embeddings:
                feats_64 = image_embeddings['backbone_fpn'][-1]  # Last level (64x64)
            else:
                # Fallback to vision_features
                feats_64 = image_embeddings['vision_features']
        elif isinstance(image_embeddings, (list, tuple)):
            # Multi-scale features - use the 64x64 level
            feats_64 = image_embeddings[-1]  # Assuming last is 64x64
        else:
            # Single scale features
            feats_64 = image_embeddings
        
        # Generate prompts using DETRLight
        detr_outputs = self.detr_head(feats_64)
        
        # Handle dictionary format from DETRLitePromptHead
        if isinstance(detr_outputs, dict):
            # Check if aux outputs are available
            if detr_outputs.get("aux") is not None:
                # aux_loss=True case - use the last layer outputs
                aux_outputs = detr_outputs["aux"]
                last_layer_output = aux_outputs[-1]
                objectness_scores = last_layer_output["scores"]
                boxes = last_layer_output["boxes"]
                class_scores = last_layer_output.get("classes")
                prompt_embeddings = last_layer_output["prompts"]
            else:
                # aux_loss=False case - use main outputs
                objectness_scores = detr_outputs["scores"]
                boxes = detr_outputs["boxes"]
                class_scores = detr_outputs.get("classes")
                prompt_embeddings = detr_outputs["prompts"]
        else:
            # Legacy tuple format (for backward compatibility)
            if len(detr_outputs) == 4:
                objectness_scores, boxes, class_scores, prompt_embeddings = detr_outputs
            else:
                objectness_scores, boxes, prompt_embeddings = detr_outputs
                class_scores = None
        
        # Filter prompts based on objectness scores
        # Use top-K prompts or threshold-based filtering
        B, K, T, D = prompt_embeddings.shape
        
        # Simple threshold-based filtering (can be improved)
        threshold = 0.5
        valid_mask = torch.sigmoid(objectness_scores) > threshold
        
        # Extract the correct tensor from image_embeddings dict
        if isinstance(image_embeddings, dict):
            image_embeddings_tensor = image_embeddings['vision_features']
        else:
            image_embeddings_tensor = image_embeddings
        
        # Process each batch item
        all_masks = []
        all_logits = []
        
        for b in range(B):
            valid_indices = torch.where(valid_mask[b])[0]
            
            if len(valid_indices) == 0:
                # No valid objects detected, return empty mask
                empty_mask = torch.zeros((1, image.shape[2], image.shape[3]), 
                                       device=image.device, dtype=torch.bool)
                empty_logits = torch.zeros((1, image.shape[2], image.shape[3]), 
                                         device=image.device)
                all_masks.append(empty_mask)
                all_logits.append(empty_logits)
                continue
            
            # Use valid prompts for mask generation
            batch_prompts = prompt_embeddings[b, valid_indices]  # (num_valid, T, D)
            
            # Reshape prompts for mask decoder: (num_valid * T, D)
            batch_prompts = batch_prompts.view(-1, D)
            
            # Use the SAM2Base's prompt encoder and mask decoder interface
            # Convert DETRLight prompts to sparse embeddings
            # Ensure proper shape: (batch_size, num_prompts, embed_dim)
            sparse_embeddings = batch_prompts.unsqueeze(0)  # Add batch dimension: (1, num_prompts, D)
            
            # Create properly shaped dense embeddings (no dense prompts for DETRLight)
            # Dense embeddings should have shape (batch_size, embed_dim, H, W)
            B_tensor, C, H, W = image_embeddings_tensor.shape
            dense_embeddings = torch.zeros(B_tensor, C, H, W, device=sparse_embeddings.device, dtype=sparse_embeddings.dtype)
            
            # Create dummy high-res features if needed
            if self.sam_mask_decoder.use_high_res_features:
                # Create dummy high-res features with correct spatial dimensions
                B, C, H, W = image_embeddings_tensor.shape
                # feat_s1: after dc1 (2x upsampled from 64x64 = 128x128), feat_s0: after dc2 (4x upsampled = 256x256)
                feat_s1 = torch.zeros(B, C//4, H*2, W*2, device=image_embeddings_tensor.device, dtype=image_embeddings_tensor.dtype)
                feat_s0 = torch.zeros(B, C//8, H*4, W*4, device=image_embeddings_tensor.device, dtype=image_embeddings_tensor.dtype)
                high_res_features = [feat_s0, feat_s1]
            else:
                high_res_features = []
            
            # Generate masks using the prompts
            mask_logits, iou_predictions, _, _ = self.sam_mask_decoder(
                image_embeddings=image_embeddings_tensor,
                image_pe=self.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=multimask_output,
                repeat_image=False,
                high_res_features=high_res_features,
            )
            
            # Convert logits to masks
            masks = mask_logits > 0.0
            
            # If multimask_output, select the best mask for each prompt
            if multimask_output and mask_logits.shape[0] > len(valid_indices):
                # Reshape to (num_valid, num_masks, H, W)
                num_masks_per_prompt = mask_logits.shape[0] // len(valid_indices)
                mask_logits = mask_logits.view(len(valid_indices), num_masks_per_prompt, 
                                             mask_logits.shape[1], mask_logits.shape[2])
                masks = masks.view(len(valid_indices), num_masks_per_prompt, 
                                 masks.shape[1], masks.shape[2])
                
                # Select best mask based on IoU predictions
                if iou_predictions is not None:
                    iou_predictions = iou_predictions.view(len(valid_indices), num_masks_per_prompt)
                    best_mask_indices = torch.argmax(iou_predictions, dim=1)
                    masks = masks[torch.arange(len(valid_indices)), best_mask_indices]
                    mask_logits = mask_logits[torch.arange(len(valid_indices)), best_mask_indices]
            
            all_masks.append(masks)
            all_logits.append(mask_logits)
        
        # Stack results
        masks = torch.cat(all_masks, dim=0)
        logits = torch.cat(all_logits, dim=0)
        
        if return_logits:
            return masks, logits
        else:
            return masks
    
    def forward_manual_prompt(
        self,
        image: torch.Tensor,
        point_coords: Optional[torch.Tensor] = None,
        point_labels: Optional[torch.Tensor] = None,
        box: Optional[torch.Tensor] = None,
        mask_input: Optional[torch.Tensor] = None,
        multimask_output: bool = True,
        return_logits: bool = False,
        **kwargs,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass in manual prompt mode using traditional prompt encoder.
        
        Args:
            image: Input image tensor (B, 3, H, W)
            point_coords: Point coordinates (B, N, 2)
            point_labels: Point labels (B, N)
            box: Bounding box (B, 4)
            mask_input: Input mask (B, 1, H, W)
            multimask_output: Whether to return multiple masks
            return_logits: Whether to return mask logits
            
        Returns:
            masks: Predicted masks
            logits: Mask logits (if return_logits=True)
        """
        # Get image embeddings
        image_embeddings = self.image_encoder(image)
        
        # Use the SAM2Base's prompt encoder and mask decoder interface
        sparse_embeddings, dense_embeddings = self.sam_prompt_encoder(
            points=(point_coords, point_labels) if point_coords is not None else (None, None),
            boxes=box,
            masks=mask_input,
        )
        
        # Generate masks using the prompts
        # Extract the correct tensor from image_embeddings dict
        if isinstance(image_embeddings, dict):
            image_embeddings_tensor = image_embeddings['vision_features']
        else:
            image_embeddings_tensor = image_embeddings
        
        # Create dummy high-res features if needed
        if self.sam_mask_decoder.use_high_res_features:
            # Create dummy high-res features with correct spatial dimensions
            B, C, H, W = image_embeddings_tensor.shape
            # feat_s1: after dc1 (2x upsampled from 64x64 = 128x128), feat_s0: after dc2 (4x upsampled = 256x256)
            feat_s1 = torch.zeros(B, C//4, H*2, W*2, device=image_embeddings_tensor.device, dtype=image_embeddings_tensor.dtype)
            feat_s0 = torch.zeros(B, C//8, H*4, W*4, device=image_embeddings_tensor.device, dtype=image_embeddings_tensor.dtype)
            high_res_features = [feat_s0, feat_s1]
        else:
            high_res_features = []
        
        mask_logits, iou_predictions, _, _ = self.sam_mask_decoder(
            image_embeddings=image_embeddings_tensor,
            image_pe=self.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output,
            repeat_image=False,
            high_res_features=high_res_features,
        )
        
        # Convert logits to masks
        masks = mask_logits > 0.0
        
        if return_logits:
            return masks, mask_logits
        else:
            return masks
    
    def forward(
        self,
        image: torch.Tensor,
        point_coords: Optional[torch.Tensor] = None,
        point_labels: Optional[torch.Tensor] = None,
        box: Optional[torch.Tensor] = None,
        mask_input: Optional[torch.Tensor] = None,
        multimask_output: bool = True,
        return_logits: bool = False,
        **kwargs,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass that automatically chooses between manual and auto prompt modes.
        
        Args:
            image: Input image tensor (B, 3, H, W)
            point_coords: Point coordinates (B, N, 2) - only used in manual mode
            point_labels: Point labels (B, N) - only used in manual mode
            box: Bounding box (B, 4) - only used in manual mode
            mask_input: Input mask (B, 1, H, W) - only used in manual mode
            multimask_output: Whether to return multiple masks
            return_logits: Whether to return mask logits
            
        Returns:
            masks: Predicted masks
            logits: Mask logits (if return_logits=True)
        """
        if self.auto_prompt_mode:
            # Auto prompt mode: use DETRLight
            return self.forward_auto_prompt(
                image=image,
                multimask_output=multimask_output,
                return_logits=return_logits,
                **kwargs,
            )
        else:
            # Manual prompt mode: use traditional prompt encoder
            return self.forward_manual_prompt(
                image=image,
                point_coords=point_coords,
                point_labels=point_labels,
                box=box,
                mask_input=mask_input,
                multimask_output=multimask_output,
                return_logits=return_logits,
                **kwargs,
            )
    
    def get_detr_predictions(
        self,
        image: torch.Tensor,
        return_boxes: bool = True,
        return_prompts: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Get DETRLight predictions without generating masks.
        
        Args:
            image: Input image tensor (B, 3, H, W)
            return_boxes: Whether to return bounding boxes
            return_prompts: Whether to return prompt embeddings
            
        Returns:
            Dictionary containing predictions
        """
        if self.detr_head is None:
            raise RuntimeError("DETRLight head is not available.")
        
        # Get image embeddings
        image_embeddings = self.image_encoder(image)
        
        # Handle the dict output from SAM2 image encoder
        if isinstance(image_embeddings, dict):
            # SAM2 image encoder returns a dict with 'backbone_fpn' key
            if 'backbone_fpn' in image_embeddings:
                feats_64 = image_embeddings['backbone_fpn'][-1]  # Last level (64x64)
            else:
                # Fallback to vision_features
                feats_64 = image_embeddings['vision_features']
        elif isinstance(image_embeddings, (list, tuple)):
            feats_64 = image_embeddings[-1]
        else:
            feats_64 = image_embeddings
        
        # Get DETRLight predictions
        detr_outputs = self.detr_head(feats_64)
        
        # Handle dictionary format from DETRLitePromptHead
        if isinstance(detr_outputs, dict):
            # Use main outputs (not aux)
            objectness_scores = detr_outputs["scores"]
            boxes = detr_outputs["boxes"]
            class_scores = detr_outputs.get("classes")
            prompt_embeddings = detr_outputs["prompts"]
        else:
            # Legacy tuple format
            if len(detr_outputs) == 4:
                objectness_scores, boxes, class_scores, prompt_embeddings = detr_outputs
            else:
                objectness_scores, boxes, prompt_embeddings = detr_outputs
                class_scores = None
        
        results = {
            'objectness_scores': objectness_scores,
        }
        
        if return_boxes:
            results['boxes'] = boxes
        
        if return_prompts:
            results['prompt_embeddings'] = prompt_embeddings
        
        if class_scores is not None:
            results['class_scores'] = class_scores
        
        return results
