# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
from typing import List, Tuple, Union, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from sam2.modeling.backbones.hieradet import Hiera
from sam2.modeling.backbones.vpt_wrappers import MultiScaleBlockVPTWrapper


class HieraVPT(Hiera):
    """
    VPT-enhanced version of the Hiera backbone.
    
    This class extends the base Hiera model with Visual Prompt Tuning capabilities
    while keeping the original backbone completely frozen. VPT functionality is
    added through thin wrapper classes that can be easily enabled/disabled.
    """
    
    def __init__(
        self,
        embed_dim: int = 96,
        num_heads: int = 1,
        drop_path_rate: float = 0.0,
        q_pool: int = 3,
        q_stride: Tuple[int, int] = (2, 2),
        stages: Tuple[int, ...] = (2, 3, 16, 3),
        dim_mul: float = 2.0,
        head_mul: float = 2.0,
        window_pos_embed_bkg_spatial_size: Tuple[int, int] = (14, 14),
        window_spec: Tuple[int, ...] = (8, 4, 14, 7),
        global_att_blocks: Tuple[int, ...] = (12, 16, 20),
        weights_path: Optional[str] = None,
        return_interm_layers: bool = True,
        vpt_enabled: bool = False,
        vpt_num_tokens: int = 16,
        **kwargs,  # Accept additional parameters from config
    ):
        # Initialize the base Hiera model
        super().__init__(
            embed_dim=embed_dim,
            num_heads=num_heads,
            drop_path_rate=drop_path_rate,
            q_pool=q_pool,
            q_stride=q_stride,
            stages=stages,
            dim_mul=dim_mul,
            head_mul=head_mul,
            window_pos_embed_bkg_spatial_size=window_pos_embed_bkg_spatial_size,
            window_spec=window_spec,
            global_att_blocks=global_att_blocks,
            weights_path=weights_path,
            return_interm_layers=return_interm_layers,
        )
        
        # VPT state
        self.vpt_enabled = False
        self.vpt_num_tokens = 0
        
        # Store original blocks for restoration
        self._original_blocks = None
        
        # VPT parameter cache
        self._vpt_param_list = None
        

        
        # Enable VPT if requested
        if vpt_enabled:
            self.enable_vpt(vpt_num_tokens)
    
    def enable_vpt(self, num_prompts: int = 16) -> None:
        """
        Enable Visual Prompt Tuning with the specified number of prompt tokens.
        
        Args:
            num_prompts: Number of prompt tokens per transformer block
        """
        if self.vpt_enabled:
            return
        
        if num_prompts <= 0:
            raise ValueError("num_prompts must be positive")
        
        # Store original blocks if not already stored
        if self._original_blocks is None:
            self._original_blocks = list(self.blocks)
        
        self.vpt_num_tokens = num_prompts
        self.vpt_enabled = True
        
        # Replace each block with VPT wrapper
        for i, block in enumerate(self.blocks):
            dev = next(block.parameters()).device
            dtype = next(block.parameters()).dtype
            wrapper = MultiScaleBlockVPTWrapper(block, num_prompts).to(device=dev, dtype=dtype)
            self.blocks[i] = wrapper
        
        # Create cached VPT parameter list
        self._vpt_param_list = nn.ParameterList([
            p for block in self.blocks
            if hasattr(block, 'get_vpt_parameters')
            for p in block.get_vpt_parameters()
        ])
        
        # Freeze all parameters, then unfreeze VPT parameters
        self._freeze_backbone()
        
        logging.info(f"VPT enabled with {num_prompts} prompt tokens per block")
    
    def disable_vpt(self) -> None:
        """
        Disable Visual Prompt Tuning and restore original blocks.
        
        Note: This will lose any trained prompt parameters.
        """
        if not self.vpt_enabled:
            return
        
        # Reconstruct the original blocks
        self._reconstruct_blocks()
        
        # Clear VPT parameter cache
        self._vpt_param_list = None
        
        self.vpt_enabled = False
        self.vpt_num_tokens = 0
        
        logging.info("VPT disabled")
    
    def vpt_parameters(self):
        """
        Get only the VPT parameters that should be trained.
        
        Returns:
            nn.ParameterList: List of VPT parameters that should be included in the optimizer
        """
        if not self.vpt_enabled or self._vpt_param_list is None:
            return nn.ParameterList()
        
        return self._vpt_param_list
    
    def save_vpt_weights(self, path: str, extra_meta: dict = None) -> None:
        """
        Save VPT weights to a separate file.
        
        Args:
            path: Path to save the VPT weights
            extra_meta: Additional metadata to include
        """
        if not self.vpt_enabled:
            raise RuntimeError("VPT must be enabled to save VPT weights")
        
        # Collect VPT parameters from cached list
        vpt_state_dict = {}
        for i, param in enumerate(self._vpt_param_list):
            vpt_state_dict[f'vpt_param_{i}'] = param.data.clone()
        
        # Prepare metadata
        meta = {
            'vpt_num_tokens': self.vpt_num_tokens,
            'num_blocks': len(self.blocks),
            'block_dims': [block.dim_out for block in self.blocks],
            'sam2_version': '1.0',  # Update as needed
            **(extra_meta or {})
        }
        
        # Save to file
        torch.save({
            'meta': meta,
            'state_dict': vpt_state_dict
        }, path)
        
        logging.info(f"VPT weights saved to {path}")
    
    def load_vpt_weights(self, path: str, strict: bool = True) -> None:
        """
        Load VPT weights from a file.
        
        Args:
            path: Path to the VPT weights file
            strict: Whether to strictly enforce matching parameter names
        """
        # Load the saved data
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        meta = checkpoint.get('meta', {})
        state_dict = checkpoint['state_dict']
        
        # Extract metadata
        num_prompts = meta.get('vpt_num_tokens', 16)
        
        # Enable VPT if not already enabled
        if not self.vpt_enabled:
            self.enable_vpt(num_prompts)
        
        # Load VPT parameters directly into the cached list
        for i, param in enumerate(self._vpt_param_list):
            key = f'vpt_param_{i}'
            if key in state_dict:
                param.data.copy_(state_dict[key])
            elif strict:
                raise RuntimeError(f"Missing VPT parameter: {key}")
        
        logging.info(f"VPT weights loaded from {path}")
    
    def _freeze_backbone(self) -> None:
        """Freeze all parameters, then unfreeze VPT parameters."""
        # Freeze everything first
        for param in self.parameters():
            param.requires_grad = False
        
        # Unfreeze VPT parameters only
        if self._vpt_param_list is not None:
            for param in self._vpt_param_list:
                param.requires_grad = True
    
    def _reconstruct_blocks(self) -> None:
        """
        Reconstruct the original blocks (this will lose VPT parameters).
        """
        if self._original_blocks is not None:
            # Restore original blocks
            self.blocks = nn.ModuleList(self._original_blocks)
            logging.info("Original blocks restored")
        else:
            logging.warning("No original blocks stored - cannot reconstruct")
    
    def get_vpt_info(self) -> dict:
        """
        Get information about the current VPT state.
        
        Returns:
            Dictionary with VPT information
        """
        if not self.vpt_enabled:
            return {'enabled': False}
        
        # Count VPT parameters
        vpt_param_count = sum(
            param.numel() for param in self.vpt_parameters()
        )
        
        return {
            'enabled': True,
            'num_tokens': self.vpt_num_tokens,
            'num_blocks': len(self.blocks),
            'vpt_param_count': vpt_param_count,
            'total_param_count': sum(p.numel() for p in self.parameters()),
        }
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward pass through the VPT-enhanced Hiera model.
        
        Args:
            x: Input tensor of shape [B, C, H, W]
            
        Returns:
            List of feature tensors from different stages
        """
        # Use the parent class forward method (it will use our wrapped blocks)
        return super().forward(x)
