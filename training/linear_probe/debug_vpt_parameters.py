#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import sys
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
from sam2.modeling.linear_probe import build_sam2_linear_probe


def debug_vpt_parameters():
    """Debug VPT parameters in detail."""
    print("🔍 VPT Parameter Debug Analysis")
    print("=" * 50)
    
    # Create model
    model = build_sam2_linear_probe(
        backbone_config={
            'embed_dim': 112,
            'num_heads': 2,
            'stages': [2, 3, 16, 3],
        },
        head_config={
            'input_dim': 896,
            'output_dim': 1,
        },
        freeze_backbone=True,
        vpt_enabled=True,
        vpt_num_tokens=16,
        device='cpu'
    )
    
    # Get backbone
    backbone = model.backbone
    
    print(f"🔧 Backbone Configuration:")
    print(f"   VPT enabled: {backbone.vpt_enabled}")
    print(f"   VPT tokens per block: {backbone.vpt_num_tokens}")
    print(f"   Number of blocks: {len(backbone.blocks)}")
    
    # Count blocks
    total_blocks = len(backbone.blocks)
    print(f"   Total blocks: {total_blocks}")
    
    print(f"   Total blocks: {total_blocks}")
    
    # Analyze VPT parameters using the new ParameterList approach
    print(f"\n🎯 VPT Parameter Analysis:")
    total_vpt_params = 0
    vpt_param_details = []
    
    # Use the new vpt_parameters() method
    for i, param in enumerate(backbone.vpt_parameters()):
        param_count = param.numel()
        total_vpt_params += param_count
        vpt_param_details.append({
            'index': i,
            'count': param_count,
            'shape': list(param.shape),
            'requires_grad': param.requires_grad
        })
        print(f"   VPT param {i}: {param_count:,} parameters (shape: {list(param.shape)}, requires_grad: {param.requires_grad})")
    
    print(f"\n📊 VPT Parameter Summary:")
    print(f"   Total VPT parameters: {total_vpt_params:,}")
    print(f"   Number of VPT parameter tensors: {len(vpt_param_details)}")
    
    # Calculate expected vs actual
    # Each block has 2 VPT parameters: k_prompts and v_prompts
    # Each parameter has shape [1, num_prompts, num_heads, head_dim]
    expected_per_block = 2  # k_prompts + v_prompts per block
    expected_total = total_blocks * expected_per_block
    
    print(f"\n🧮 Expected vs Actual:")
    print(f"   Expected: {total_blocks} blocks × {expected_per_block} VPT tensors = {expected_total} tensors")
    print(f"   Actual: {len(vpt_param_details)} VPT tensors")
    print(f"   Difference: {len(vpt_param_details) - expected_total} tensors")
    
    # Analyze parameter types
    print(f"\n🔍 Parameter Type Analysis:")
    k_prompts_count = 0
    v_prompts_count = 0
    
    for i, param in enumerate(backbone.vpt_parameters()):
        if i % 2 == 0:  # Even indices are k_prompts
            k_prompts_count += 1
        else:  # Odd indices are v_prompts
            v_prompts_count += 1
    
    print(f"   k_prompts tensors: {k_prompts_count}")
    print(f"   v_prompts tensors: {v_prompts_count}")
    
    # Check dimensions and calculate total parameters
    print(f"\n📏 Parameter Dimensions:")
    total_k_params = 0
    total_v_params = 0
    
    for i, param in enumerate(backbone.vpt_parameters()):
        param_type = "k_prompts" if i % 2 == 0 else "v_prompts"
        param_count = param.numel()
        if i % 2 == 0:
            total_k_params += param_count
        else:
            total_v_params += param_count
        print(f"   {param_type} {i//2}: {param_count:,} parameters (shape: {list(param.shape)})")
    
    print(f"\n📋 Parameter Counts:")
    print(f"   Total k_prompts parameters: {total_k_params:,}")
    print(f"   Total v_prompts parameters: {total_v_params:,}")
    print(f"   Total VPT parameters: {total_vpt_params:,}")
    
    # Calculate per-block breakdown
    print(f"\n📋 Per-Block Breakdown:")
    for block_idx in range(total_blocks):
        block_k_params = 0
        block_v_params = 0
        
        # Each block contributes 2 parameters to the ParameterList
        param_idx = block_idx * 2
        if param_idx < len(vpt_param_details):
            block_k_params = vpt_param_details[param_idx]['count']
        if param_idx + 1 < len(vpt_param_details):
            block_v_params = vpt_param_details[param_idx + 1]['count']
        
        block_total = block_k_params + block_v_params
        print(f"   Block {block_idx}: {block_total:,} parameters ({block_k_params:,} k + {block_v_params:,} v)")
    
    # Check trainable parameters
    print(f"\n🔍 Trainable Parameter Analysis:")
    trainable_vpt_params = sum(1 for param in backbone.vpt_parameters() if param.requires_grad)
    frozen_vpt_params = len(vpt_param_details) - trainable_vpt_params
    
    print(f"   Trainable VPT parameters: {trainable_vpt_params}")
    print(f"   Frozen VPT parameters: {frozen_vpt_params}")
    
    # Check backbone freezing
    print(f"\n🔒 Backbone Freezing Analysis:")
    total_backbone_params = sum(p.numel() for p in backbone.parameters())
    trainable_backbone_params = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    frozen_backbone_params = total_backbone_params - trainable_backbone_params
    
    print(f"   Total backbone parameters: {total_backbone_params:,}")
    print(f"   Trainable backbone parameters: {trainable_backbone_params:,}")
    print(f"   Frozen backbone parameters: {frozen_backbone_params:,}")
    print(f"   Freezing ratio: {frozen_backbone_params/total_backbone_params*100:.1f}% frozen")
    
    return {
        'total_blocks': total_blocks,
        'total_vpt_params': total_vpt_params,
        'expected_tensors': expected_total,
        'vpt_param_details': vpt_param_details,
        'trainable_vpt_params': trainable_vpt_params,
        'frozen_backbone_params': frozen_backbone_params
    }


if __name__ == "__main__":
    debug_vpt_parameters()
