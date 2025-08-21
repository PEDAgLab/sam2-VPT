# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from sam2.modeling.backbones.hieradet import MultiScaleAttention, MultiScaleBlock, do_pool


class MultiScaleAttentionVPTWrapper(nn.Module):
    """
    Thin wrapper around MultiScaleAttention that injects KV-only prompt tokens.
    
    This wrapper preserves the original attention mechanism while augmenting
    only the key and value matrices with learnable prompt tokens. The query
    matrix remains tied to the H×W grid to maintain spatial relationships.
    
    Uses direct parameterization of K and V prompts to avoid parameter explosion:
    - k_prompts: [1, num_prompts, num_heads, head_dim]
    - v_prompts: [1, num_prompts, num_heads, head_dim]
    This keeps VPT parameters at O(p·Σ dᵢ) instead of O(d²) per block.
    """
    
    def __init__(self, base_attention: MultiScaleAttention, num_prompts: int):
        super().__init__()
        
        self.base_attention = base_attention
        self.num_prompts = num_prompts
        
        # Mirror all attributes from base_attention to ensure compatibility
        self.dim = base_attention.dim
        self.dim_out = base_attention.dim_out
        self.num_heads = base_attention.num_heads
        self.q_pool = base_attention.q_pool
        self.qkv = base_attention.qkv
        self.proj = base_attention.proj
        
        # Freeze all parameters in the base attention module
        for param in self.base_attention.parameters():
            param.requires_grad = False
        
        # Parameterize K and V directly: learn k_prompts and v_prompts tensors
        # Shape: [1, num_prompts, dim_out] for each (in output space, not input space)
        # Use dim_out (output dimension) to match the QKV projection output
        self.k_prompts = nn.Parameter(
            torch.randn(1, num_prompts, self.dim_out) * 1e-3
        )
        self.v_prompts = nn.Parameter(
            torch.randn(1, num_prompts, self.dim_out) * 1e-3
        )
        
        # Register VPT parameters for easy access
        self.vpt_parameters = nn.ParameterList([self.k_prompts, self.v_prompts])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with KV-only prompt injection.
        
        Args:
            x: Input tensor of shape [B, H, W, C]
            
        Returns:
            Output tensor of same shape as input
        """
        B, H, W, _ = x.shape
        
        # Get Q, K, V from the base attention's qkv projection
        qkv = self.base_attention.qkv(x).reshape(B, H * W, 3, self.base_attention.num_heads, -1)
        q, k, v = torch.unbind(qkv, 2)  # [B, H*W, num_heads, C]
        
        # Handle Q pooling if present (for stage changes)
        if self.base_attention.q_pool:
            # q: [B, HW, heads, C] -> fold heads into channels BEFORE pooling
            q2d = q.reshape(B, H, W, self.base_attention.num_heads * q.shape[-1])  # [B,H,W,heads*C]
            q2d = do_pool(q2d, self.base_attention.q_pool)  # use the same do_pool as baseline
            H, W = q2d.shape[1:3]
            q = q2d.reshape(B, H*W, self.base_attention.num_heads, -1)
        
        # Process prompt tokens for K/V augmentation
        if self.num_prompts > 0:
            # Expand prompts to batch size
            k_prompts = self.k_prompts.expand(B, -1, -1)  # [B, num_prompts, dim]
            v_prompts = self.v_prompts.expand(B, -1, -1)  # [B, num_prompts, dim]
            
            # Use prompts directly in hidden space (no projection)
            # Reshape to match the attention format: [B, num_prompts, num_heads, head_dim]
            head_dim = self.dim_out // self.base_attention.num_heads
            k_prompts = k_prompts.reshape(B, self.num_prompts, self.base_attention.num_heads, head_dim)
            v_prompts = v_prompts.reshape(B, self.num_prompts, self.base_attention.num_heads, head_dim)
            
            # Concatenate prompt K/V with image K/V
            k = torch.cat([k, k_prompts], dim=1)  # [B, H*W + num_prompts, num_heads, head_dim]
            v = torch.cat([v, v_prompts], dim=1)  # [B, H*W + num_prompts, num_heads, head_dim]
        
        # Apply scaled dot-product attention
        # Torch's SDPA expects [B, num_heads, seq_len, C]
        x = F.scaled_dot_product_attention(
            q.transpose(1, 2),  # [B, num_heads, H*W, C]
            k.transpose(1, 2),  # [B, num_heads, H*W + num_prompts, C]
            v.transpose(1, 2),  # [B, num_heads, H*W + num_prompts, C]
        )
        
        # Transpose back and reshape
        x = x.transpose(1, 2)  # [B, H*W, num_heads, C]
        x = x.reshape(B, H, W, -1)
        
        # Apply final projection
        x = self.base_attention.proj(x)
        
        return x
    
    def get_vpt_parameters(self):
        """
        Get all VPT parameters from this wrapper.
        
        Returns:
            Iterator over VPT parameters
        """
        for param in self.vpt_parameters:
            yield param

class MultiScaleBlockVPTWrapper(nn.Module):
    """
    Wrapper around MultiScaleBlock that integrates VPT through attention wrapper.
    
    This wrapper replaces the attention component with a VPT-enabled version
    while keeping all other components (MLP, norms, etc.) unchanged.
    """
    
    def __init__(self, base_block: MultiScaleBlock, num_prompts: int):
        super().__init__()
        
        self.base_block = base_block
        self.num_prompts = num_prompts
        
        # Replace the attention module with VPT wrapper
        self.attn = MultiScaleAttentionVPTWrapper(base_block.attn, num_prompts)
        
        # Don't create duplicate references - just use the base_block components
        # This avoids the parameter duplication issue
        # We'll access these through base_block to avoid parameter duplication
        # self.norm1 = base_block.norm1  # Don't create direct reference
        # self.norm2 = base_block.norm2  # Don't create direct reference
        # self.mlp = base_block.mlp      # Don't create direct reference
        # self.drop_path = base_block.drop_path  # Don't create direct reference
        # self.proj = getattr(base_block, 'proj', None)  # Don't create direct reference
        
        # Mirror essential attributes from base_block to ensure compatibility
        self.dim = base_block.dim
        self.dim_out = base_block.dim_out
        self.window_size = base_block.window_size
        self.pool = base_block.pool
        self.q_stride = base_block.q_stride
        
        # Freeze all parameters in the base block (including its original attention module)
        # We use our own VPT wrapper (self.attn) instead of base_block.attn
        for param in self.base_block.parameters():
            param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the VPT-enabled block.
        
        Args:
            x: Input tensor of shape [B, H, W, C]
            
        Returns:
            Output tensor of same shape as input
        """
        shortcut = x
        
        # First normalization
        x = self.base_block.norm1(x)
        
        # Skip connection projection if dimensions don't match
        if self.dim != self.dim_out:
            shortcut = self._do_pool(self.base_block.proj(x), self.pool)
        
        # Window partition if needed
        window_size = self.window_size
        if window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = self._window_partition(x, window_size)
        
        # Apply VPT-enabled attention
        x = self.attn(x)
        
        # Handle Q stride changes
        if self.q_stride:
            window_size = self.window_size // self.q_stride[0]
            H, W = shortcut.shape[1:3]
            
            pad_h = (window_size - H % window_size) % window_size
            pad_w = (window_size - W % window_size) % window_size
            pad_hw = (H + pad_h, W + pad_w)
        
        # Window unpartition if needed
        if self.window_size > 0:
            x = self._window_unpartition(x, window_size, pad_hw, (H, W))
        
        # First residual connection
        x = shortcut + self.base_block.drop_path(x)
        
        # Second normalization and MLP
        x = x + self.base_block.drop_path(self.base_block.mlp(self.base_block.norm2(x)))
        
        return x
    
    def get_vpt_parameters(self):
        """
        Get all VPT parameters from this wrapper.
        
        Returns:
            Iterator over VPT parameters
        """
        # Get VPT parameters from the attention wrapper
        for param in self.attn.get_vpt_parameters():
            yield param
    
    def _do_pool(self, x: torch.Tensor, pool: nn.Module) -> torch.Tensor:
        """Helper function to apply pooling."""
        if pool is None:
            return x
        # (B, H, W, C) -> (B, C, H, W)
        x = x.permute(0, 3, 1, 2)
        x = pool(x)
        # (B, C, H', W') -> (B, H', W', C)
        x = x.permute(0, 2, 3, 1)
        return x
    
    def _window_partition(self, x: torch.Tensor, window_size: int):
        """Helper function for window partitioning."""
        from sam2.modeling.backbones.utils import window_partition
        return window_partition(x, window_size)
    
    def _window_unpartition(self, x: torch.Tensor, window_size: int, pad_hw, hw):
        """Helper function for window unpartitioning."""
        from sam2.modeling.backbones.utils import window_unpartition
        return window_unpartition(x, window_size, pad_hw, hw)
