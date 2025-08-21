# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
from typing import List, Optional, Tuple, Union, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sam2.modeling.sam2_utils import MLP
from sam2.modeling.position_encoding import PositionEmbeddingSine


class DETRLitePromptHead(nn.Module):
    """
    DETR-style head for predicting objects from SAM2 backbone features.
    
    Input: SAM2 backbone features (B, 256, 64, 64)
    Output: For each of K objects:
        - Objectness score s_i
        - Optional bounding box b_i = (c_x, c_y, w, h) on 64x64 grid
        - Optional prompt embeddings e_i (256) for SAM2 mask decoder
    
    Key features:
    - Set prediction via Hungarian matching (no duplicates)
    - Learnable queries
    - Transformer decoder with cross-attention to backbone features
    - Positional encodings (sine 2D or learned)
    """
    
    def __init__(
        self,
        d_model: int = 256,
        num_queries: int = 12,
        num_decoder_layers: int = 3,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        activation: str = "gelu",
        num_prompt_tokens: int = 1,

        aux_loss: bool = False,
        # Prompting configuration
        prompt_mode: str = "auto",  # "manual" or "auto"
        # Detection configuration
        num_classes: int = 80,  # Number of object classes to detect
        generate_boxes: bool = True,  # Whether to generate bounding boxes
        objectness_threshold: float = 0.5,  # Threshold for objectness scores
        # Prompt generation configuration
        prompts_per_detection: int = 1,  # Number of prompts to generate per detection
        negative_prompts_per_detection: int = 0,  # Number of negative prompts per detection
        num_detection_tokens: int = 1,  # Number of detection tokens per prompt
        # Advanced configuration
        use_class_agnostic: bool = False,  # Whether to use class-agnostic detection
        enable_negative_sampling: bool = False,  # Whether to enable negative prompt sampling
        prompt_diversity_weight: float = 0.1,  # Weight for prompt diversity loss
        box_confidence_threshold: float = 0.7,  # Confidence threshold for box filtering
        # Training configuration
        focal_loss_alpha: float = 0.25,  # Alpha parameter for focal loss
        focal_loss_gamma: float = 2.0,  # Gamma parameter for focal loss
        box_loss_weight: float = 1.0,  # Weight for box regression loss
        prompt_loss_weight: float = 1.0,  # Weight for prompt generation loss
    ):
        super().__init__()
        
        self.d_model = d_model
        self.num_queries = num_queries
        self.num_decoder_layers = num_decoder_layers
        self.num_prompt_tokens = num_prompt_tokens
        self.aux_loss = aux_loss
        
        # Store all configuration parameters
        self.prompt_mode = prompt_mode
        self.num_classes = num_classes
        self.generate_boxes = generate_boxes
        self.objectness_threshold = objectness_threshold
        self.prompts_per_detection = prompts_per_detection
        self.negative_prompts_per_detection = negative_prompts_per_detection
        self.num_detection_tokens = num_detection_tokens
        self.use_class_agnostic = use_class_agnostic
        self.enable_negative_sampling = enable_negative_sampling
        self.prompt_diversity_weight = prompt_diversity_weight
        self.box_confidence_threshold = box_confidence_threshold
        self.focal_loss_alpha = focal_loss_alpha
        self.focal_loss_gamma = focal_loss_gamma
        self.box_loss_weight = box_loss_weight
        self.prompt_loss_weight = prompt_loss_weight
        
        # Learnable query embeddings (content embeddings)
        self.query_embed = nn.Embedding(num_queries, d_model)
        
        # Learnable query positional embeddings (added before each decoder layer)
        self.query_pos_embed = nn.Embedding(num_queries, d_model)
        
        # Positional encoding for backbone features (always use sine encoding)
        self.pos_encoding = PositionEmbeddingSine(d_model)
        
        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)
        
        # Prediction heads
        self.objectness_head = MLP(d_model, d_model, 1, 2)
        
        # Box head - only create if boxes are enabled
        if self.generate_boxes:
            self.box_head = MLP(d_model, d_model, 4, 2)
        else:
            self.box_head = None
        
        # Class head - only create if not class-agnostic
        if not self.use_class_agnostic and self.num_classes > 1:
            self.class_head = MLP(d_model, d_model, num_classes, 2)
        else:
            self.class_head = None
        
        # Prompt head - adjusted for multiple prompts per detection
        total_prompts_per_detection = self.prompts_per_detection + self.negative_prompts_per_detection
        total_tokens = total_prompts_per_detection * self.num_detection_tokens * d_model
        self.prompt_head = MLP(d_model, d_model, total_tokens, 2)
        
        # Initialize weights
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Initialize weights following DETR conventions."""
        # Initialize query embeddings
        nn.init.normal_(self.query_embed.weight, std=0.02)
        nn.init.normal_(self.query_pos_embed.weight, std=0.02)
        
        # Initialize transformer decoder
        for p in self.decoder.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        
        # Initialize prediction heads
        heads_to_init = [self.objectness_head, self.prompt_head]
        if self.box_head is not None:
            heads_to_init.append(self.box_head)
        if self.class_head is not None:
            heads_to_init.append(self.class_head)
            
        for module in heads_to_init:
            for p in module.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
    
    def _tokenize_features(self, feats_64: torch.Tensor) -> torch.Tensor:
        """
        Tokenize backbone features.
        
        Args:
            feats_64: (B, 256, 64, 64) backbone features
            
        Returns:
            X: (B, 4096, 256) flattened and transposed features
        """
        B, C, H, W = feats_64.shape
        # Flatten spatial dimensions and transpose
        X = feats_64.flatten(2).transpose(1, 2)  # (B, H*W, C)
        return X
    
    def _add_positional_encoding(
        self, 
        X: torch.Tensor, 
        feats_64: torch.Tensor
    ) -> torch.Tensor:
        """
        Add positional encoding to tokenized features.
        
        Args:
            X: (B, 4096, 256) tokenized features
            feats_64: (B, 256, 64, 64) original features for shape reference
            
        Returns:
            X: (B, 4096, 256) features with positional encoding
        """
        # Generate 2D sine positional encoding
        pos_encoding = self.pos_encoding(feats_64)  # (B, d_model, H, W)
        pos_encoding = pos_encoding.flatten(2).transpose(1, 2)  # (B, H*W, d_model)
        
        X = X + pos_encoding
        return X
    
    def _prepare_queries(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prepare learnable queries for the decoder.
        
        Args:
            batch_size: Batch size
            
        Returns:
            queries: (B, K, 256) query content embeddings (initialized to zero)
            query_pos: (B, K, 256) query positional embeddings
        """
        # Following canonical DETR: queries are zero-initialized
        queries = torch.zeros(batch_size, self.num_queries, self.d_model, 
                            device=self.query_embed.weight.device, 
                            dtype=self.query_embed.weight.dtype)
        
        # Query positional embeddings are learned and added before each layer
        query_pos = self.query_pos_embed.weight.unsqueeze(0).expand(batch_size, -1, -1)
        
        return queries, query_pos
    
    def _decode_queries(
        self, 
        queries: torch.Tensor, 
        query_pos: torch.Tensor,
        memory: torch.Tensor
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        Decode queries through transformer decoder.
        
        Args:
            queries: (B, K, 256) query content embeddings (initialized to zero)
            query_pos: (B, K, 256) query positional embeddings
            memory: (B, 4096, 256) encoded backbone features
            
        Returns:
            If aux_loss=False: (B, K, 256) final query states
            If aux_loss=True: List of (B, K, 256) query states for each layer
        """
        if self.aux_loss:
            # Return intermediate outputs from each decoder layer
            intermediate_outputs = []
            hidden_states = queries
            
            for layer in self.decoder.layers:
                # Add positional embeddings before each layer (canonical DETR pattern)
                query_input = hidden_states + query_pos
                hidden_states = layer(query_input, memory)
                intermediate_outputs.append(hidden_states)
            
            return intermediate_outputs
        else:
            # Apply decoder with positional embeddings added before each layer
            hidden_states = queries
            
            for layer in self.decoder.layers:
                # Add positional embeddings before each layer (canonical DETR pattern)
                query_input = hidden_states + query_pos
                hidden_states = layer(query_input, memory)
            
            return hidden_states
    
    def _apply_prediction_heads(
        self, 
        query_states: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """
        Apply prediction heads to query states.
        
        Args:
            query_states: (B, K, 256) query states
            
        Returns:
            objectness_scores: (B, K) objectness logits
            boxes: (B, K, 4) normalized boxes (cx, cy, w, h) in [0, 1] or None
            class_scores: (B, K, num_classes) class logits or None
            prompt_embeddings: (B, K, T, 256) prompt embeddings
        """
        B, K, _ = query_states.shape
        
        # Objectness scores
        objectness_scores = self.objectness_head(query_states).squeeze(-1)  # (B, K)
        
        # Bounding boxes (normalized to [0, 1] on 64x64 grid)
        boxes = None
        if self.box_head is not None:
            boxes = torch.sigmoid(self.box_head(query_states))  # (B, K, 4)
            # Clamp width and height to avoid zero/negative values (non-in-place)
            boxes = torch.cat([
                boxes[..., :2],  # cx, cy unchanged
                torch.clamp(boxes[..., 2:], min=1e-4)  # w, h >= eps
            ], dim=-1)
        
        # Class scores
        class_scores = None
        if self.class_head is not None:
            class_scores = self.class_head(query_states)  # (B, K, num_classes)
        
        # Prompt embeddings
        prompt_logits = self.prompt_head(query_states)  # (B, K, total_tokens*256)
        total_prompts_per_detection = self.prompts_per_detection + self.negative_prompts_per_detection
        total_tokens = total_prompts_per_detection * self.num_detection_tokens
        prompt_embeddings = prompt_logits.view(B, K, total_tokens, self.d_model)
        
        return objectness_scores, boxes, class_scores, prompt_embeddings
    
    def forward(
        self, 
        feats_64: torch.Tensor
    ) -> Dict[str, Union[torch.Tensor, Optional[torch.Tensor], Optional[List[Dict[str, torch.Tensor]]]]]:
        """
        Forward pass through DETRLitePromptHead.
        
        Args:
            feats_64: (B, 256, 64, 64) SAM2 backbone features
            
        Returns:
            Dictionary with consistent structure:
            {
                "scores": (B, K) objectness logits,
                "boxes": Optional[(B, K, 4)] normalized boxes (cx, cy, w, h) in [0, 1],
                "prompts": (B, K, T, 256) prompt embeddings,
                "classes": Optional[(B, K, C)] class logits,
                "aux": Optional[List[Dict]] auxiliary outputs for each decoder layer
            }
        """
        B = feats_64.shape[0]
        
        # Tokenize features
        X = self._tokenize_features(feats_64)  # (B, 4096, 256)
        
        # Add positional encoding
        X = self._add_positional_encoding(X, feats_64)  # (B, 4096, 256)
        
        # Prepare queries
        queries, query_pos = self._prepare_queries(B)  # (B, K, 256), (B, K, 256)
        
        # Decode queries
        decoder_outputs = self._decode_queries(queries, query_pos, X)
        
        if self.aux_loss:
            # Apply prediction heads to each decoder layer output
            aux_outputs = []
            
            for layer_output in decoder_outputs:
                outputs = self._apply_prediction_heads(layer_output)
                if len(outputs) == 4:
                    obj_scores, boxes, class_scores, prompts = outputs
                else:
                    obj_scores, boxes, prompts = outputs
                    class_scores = None
                
                # Package auxiliary outputs with same structure as main output
                aux_dict = {
                    "scores": obj_scores,
                    "boxes": boxes,
                    "prompts": prompts,
                    "classes": class_scores
                }
                aux_outputs.append(aux_dict)
            
            # Use the final layer output for main results
            final_outputs = self._apply_prediction_heads(decoder_outputs[-1])
            if len(final_outputs) == 4:
                obj_scores, boxes, class_scores, prompts = final_outputs
            else:
                obj_scores, boxes, prompts = final_outputs
                class_scores = None
            
            return {
                "scores": obj_scores,
                "boxes": boxes,
                "prompts": prompts,
                "classes": class_scores,
                "aux": aux_outputs
            }
        else:
            # Apply prediction heads to final output
            outputs = self._apply_prediction_heads(decoder_outputs)
            if len(outputs) == 4:
                obj_scores, boxes, class_scores, prompts = outputs
            else:
                obj_scores, boxes, prompts = outputs
                class_scores = None
            
            return {
                "scores": obj_scores,
                "boxes": boxes,
                "prompts": prompts,
                "classes": class_scores,
                "aux": None
            }
    
    def get_learnable_parameters(self) -> List[nn.Parameter]:
        """Get list of learnable parameters for optimization."""
        return list(self.parameters())
    
    def get_num_parameters(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_config(self) -> Dict[str, Any]:
        """
        Get the current configuration of the DETRLitePromptHead.
        
        Returns:
            Dictionary containing all configuration parameters
        """
        return {
            'd_model': self.d_model,
            'num_queries': self.num_queries,
            'num_decoder_layers': self.num_decoder_layers,
            'num_prompt_tokens': self.num_prompt_tokens,
            'aux_loss': self.aux_loss,
            'prompt_mode': self.prompt_mode,
            'num_classes': self.num_classes,
            'generate_boxes': self.generate_boxes,
            'objectness_threshold': self.objectness_threshold,
            'prompts_per_detection': self.prompts_per_detection,
            'negative_prompts_per_detection': self.negative_prompts_per_detection,
            'num_detection_tokens': self.num_detection_tokens,
            'use_class_agnostic': self.use_class_agnostic,
            'enable_negative_sampling': self.enable_negative_sampling,
            'prompt_diversity_weight': self.prompt_diversity_weight,
            'box_confidence_threshold': self.box_confidence_threshold,
            'focal_loss_alpha': self.focal_loss_alpha,
            'focal_loss_gamma': self.focal_loss_gamma,
            'box_loss_weight': self.box_loss_weight,
            'prompt_loss_weight': self.prompt_loss_weight,
        }
    
    def set_config(self, **kwargs):
        """
        Update configuration parameters.
        
        Args:
            **kwargs: Configuration parameters to update
        """
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown configuration parameter: {key}")
