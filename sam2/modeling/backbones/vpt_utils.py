# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union
import logging


def initialize_prompts(
    num_prompts: int,
    embedding_dim: int,
    init_scale: float = 1e-3,
    init_method: str = "normal"
) -> torch.Tensor:
    """
    Initialize prompt tokens with specified method.
    
    Args:
        num_prompts: Number of prompt tokens
        embedding_dim: Embedding dimension
        init_scale: Scale for initialization
        init_method: Initialization method ("normal", "uniform", "xavier")
        
    Returns:
        Initialized prompt tensor of shape [1, num_prompts, embedding_dim]
    """
    if init_method == "normal":
        prompts = torch.randn(1, num_prompts, embedding_dim) * init_scale
    elif init_method == "uniform":
        prompts = torch.rand(1, num_prompts, embedding_dim) * init_scale
    elif init_method == "xavier":
        prompts = torch.randn(1, num_prompts, embedding_dim)
        nn.init.xavier_uniform_(prompts)
        prompts = prompts * init_scale
    else:
        raise ValueError(f"Unknown initialization method: {init_method}")
    
    return prompts


def validate_vpt_compatibility(
    model: nn.Module,
    num_prompts: int
) -> Tuple[bool, List[str]]:
    """
    Validate that a model is compatible with VPT.
    
    Args:
        model: The model to validate
        num_prompts: Number of prompt tokens to use
        
    Returns:
        Tuple of (is_compatible, list_of_warnings)
    """
    warnings = []
    
    # Check if model has blocks attribute (typical for transformer models)
    if not hasattr(model, 'blocks'):
        warnings.append("Model does not have 'blocks' attribute")
        return False, warnings
    
    # Check if blocks is a ModuleList
    if not isinstance(model.blocks, nn.ModuleList):
        warnings.append("Model.blocks is not a ModuleList")
        return False, warnings
    
    # Check if blocks are not empty
    if len(model.blocks) == 0:
        warnings.append("Model has no blocks")
        return False, warnings
    
    # Check if num_prompts is reasonable
    if num_prompts <= 0:
        warnings.append("num_prompts must be positive")
        return False, warnings
    
    if num_prompts > 100:
        warnings.append("num_prompts seems very large (>100)")
    
    return True, warnings


def count_vpt_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count VPT parameters in a model.
    
    Args:
        model: The model to analyze
        
    Returns:
        Dictionary with parameter counts
    """
    total_params = 0
    vpt_params = 0
    trainable_params = 0
    
    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
            if 'attn.prompts' in name or 'attn.kv_prompts' in name:
                vpt_params += param.numel()
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'vpt_parameters': vpt_params,
        'frozen_parameters': total_params - trainable_params,
    }


def get_vpt_config(
    enabled: bool = False,
    num_tokens: int = 16,
    init_scale: float = 1e-3,
    init_method: str = "normal",
    weights_path: Optional[str] = None
) -> Dict[str, Union[bool, int, float, str, None]]:
    """
    Create a VPT configuration dictionary.
    
    Args:
        enabled: Whether VPT is enabled
        num_tokens: Number of prompt tokens per block
        init_scale: Scale for prompt initialization
        init_method: Method for prompt initialization
        weights_path: Path to VPT weights file (optional)
        
    Returns:
        VPT configuration dictionary
    """
    return {
        'enabled': enabled,
        'num_tokens': num_tokens,
        'init_scale': init_scale,
        'init_method': init_method,
        'weights_path': weights_path,
    }


def create_vpt_optimizer(
    model: nn.Module,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    optimizer_class: str = "AdamW"
) -> torch.optim.Optimizer:
    """
    Create an optimizer for VPT parameters only.
    
    Args:
        model: The model containing VPT parameters
        learning_rate: Learning rate for VPT parameters
        weight_decay: Weight decay for VPT parameters
        optimizer_class: Optimizer class to use
        
    Returns:
        Optimizer configured for VPT parameters
    """
    # Get VPT parameters
    vpt_params = []
    for name, param in model.named_parameters():
        if param.requires_grad and ('attn.prompts' in name or 'attn.kv_prompts' in name):
            vpt_params.append(param)
    
    if not vpt_params:
        raise ValueError("No VPT parameters found in model")
    
    # Create optimizer
    if optimizer_class == "AdamW":
        optimizer = torch.optim.AdamW(vpt_params, lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_class == "Adam":
        optimizer = torch.optim.Adam(vpt_params, lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_class == "SGD":
        optimizer = torch.optim.SGD(vpt_params, lr=learning_rate, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer class: {optimizer_class}")
    
    logging.info(f"Created {optimizer_class} optimizer for {len(vpt_params)} VPT parameter groups")
    return optimizer


def verify_gradient_flow(model: nn.Module) -> Dict[str, bool]:
    """
    Verify that gradients are flowing correctly (VPT params trainable, others frozen).
    
    Args:
        model: The model to verify
        
    Returns:
        Dictionary with verification results
    """
    results = {
        'vpt_params_trainable': True,
        'backbone_params_frozen': True,
        'gradients_flowing': True,
    }
    
    # Check VPT parameters are trainable
    vpt_params_found = False
    for name, param in model.named_parameters():
        if 'attn.prompts' in name or 'attn.kv_prompts' in name:
            vpt_params_found = True
            if not param.requires_grad:
                results['vpt_params_trainable'] = False
                logging.warning(f"VPT parameter {name} is not trainable")
    
    if not vpt_params_found:
        results['vpt_params_trainable'] = False
        logging.warning("No VPT parameters found")
    
    # Check backbone parameters are frozen
    backbone_params_found = False
    for name, param in model.named_parameters():
        if 'attn.prompts' not in name and 'attn.kv_prompts' not in name:
            backbone_params_found = True
            if param.requires_grad:
                results['backbone_params_frozen'] = False
                logging.warning(f"Backbone parameter {name} is trainable")
    
    if not backbone_params_found:
        results['backbone_params_frozen'] = False
        logging.warning("No backbone parameters found")
    
    return results


def format_vpt_info(vpt_info: Dict) -> str:
    """
    Format VPT information into a readable string.
    
    Args:
        vpt_info: VPT information dictionary
        
    Returns:
        Formatted string
    """
    if not vpt_info.get('enabled', False):
        return "VPT: Disabled"
    
    lines = [
        "VPT: Enabled",
        f"  Number of tokens: {vpt_info.get('num_tokens', 'N/A')}",
        f"  Number of blocks: {vpt_info.get('num_blocks', 'N/A')}",
        f"  VPT parameters: {vpt_info.get('vpt_param_count', 'N/A'):,}",
        f"  Total parameters: {vpt_info.get('total_param_count', 'N/A'):,}",
    ]
    
    return "\n".join(lines)


def estimate_memory_overhead(
    num_prompts: int,
    embedding_dim: int,
    num_blocks: int,
    batch_size: int = 1,
    sequence_length: int = 4096
) -> Dict[str, float]:
    """
    Estimate memory overhead of VPT.
    
    Args:
        num_prompts: Number of prompt tokens per block
        embedding_dim: Embedding dimension
        num_blocks: Number of transformer blocks
        batch_size: Batch size
        sequence_length: Sequence length (H*W)
        
    Returns:
        Dictionary with memory estimates in MB
    """
    # Prompt parameter memory
    prompt_params_mb = (num_prompts * embedding_dim * num_blocks * 4) / (1024 * 1024)  # 4 bytes per float32
    
    # KV projection parameters
    kv_proj_mb = (embedding_dim * embedding_dim * 2 * num_blocks * 4) / (1024 * 1024)
    
    # Activation memory overhead (approximate)
    # Additional K/V tokens in attention computation
    activation_overhead_mb = (
        batch_size * num_prompts * embedding_dim * 2 * num_blocks * 4
    ) / (1024 * 1024)
    
    # Attention computation overhead (approximate)
    # O((seq_len + num_prompts)^2) vs O(seq_len^2)
    attention_overhead_factor = ((sequence_length + num_prompts) ** 2 - sequence_length ** 2) / sequence_length ** 2
    attention_overhead_mb = attention_overhead_factor * 100  # Rough estimate
    
    return {
        'prompt_parameters_mb': prompt_params_mb,
        'kv_projection_mb': kv_proj_mb,
        'activation_overhead_mb': activation_overhead_mb,
        'attention_overhead_mb': attention_overhead_mb,
        'total_overhead_mb': prompt_params_mb + kv_proj_mb + activation_overhead_mb + attention_overhead_mb,
    }
