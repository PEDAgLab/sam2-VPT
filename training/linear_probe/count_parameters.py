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


def count_parameters():
    """Count parameters in different components."""
    print("🔢 Parameter Count Analysis")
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
    
    # Count total parameters
    total_params = sum(p.numel() for p in model.parameters())
    
    # Count head parameters
    head_params = sum(p.numel() for p in model.head.parameters())
    
    # Count VPT parameters
    vpt_params = sum(p.numel() for p in model.backbone.vpt_parameters())
    
    # Count backbone parameters (excluding VPT)
    backbone_params = sum(p.numel() for p in model.backbone.parameters()) - vpt_params
    
    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.get_trainable_parameters())
    
    print(f"📊 Parameter Breakdown:")
    print(f"   Total model parameters: {total_params:,}")
    print(f"   Backbone parameters (frozen): {backbone_params:,}")
    print(f"   VPT parameters: {vpt_params:,}")
    print(f"   Linear probe head parameters: {head_params:,}")
    print(f"   Trainable parameters (head only): {head_params:,}")
    print(f"   Trainable parameters (head + VPT): {trainable_params:,}")
    
    print(f"\n🔧 Linear Probe Head Details:")
    print(f"   Input dimension: {model.head.input_dim}")
    print(f"   Output dimension: {model.head.output_dim}")
    print(f"   Conv2d parameters: {head_params:,}")
    
    # Break down head parameters
    for name, param in model.head.named_parameters():
        print(f"     {name}: {param.numel():,} parameters")
    
    print(f"\n🎯 VPT Details:")
    print(f"   VPT enabled: {model.vpt_enabled}")
    print(f"   VPT tokens per block: {model.vpt_num_tokens}")
    print(f"   Total VPT parameters: {vpt_params:,}")
    
    # Count VPT parameters by type
    vpt_weight_params = 0
    vpt_bias_params = 0
    
    for name, param in model.backbone.named_parameters():
        if 'attn.prompts' in name or 'attn.kv_prompts' in name:
            if 'weight' in name:
                vpt_weight_params += param.numel()
            elif 'bias' in name:
                vpt_bias_params += param.numel()
    
    print(f"     VPT weight parameters: {vpt_weight_params:,}")
    print(f"     VPT bias parameters: {vpt_bias_params:,}")
    
    print(f"\n💡 Training Modes:")
    print(f"   Head-only training: {head_params:,} parameters")
    print(f"   VPT + Head training: {trainable_params:,} parameters")
    print(f"   Full model training: {total_params:,} parameters")
    
    # Calculate percentages
    head_pct = (head_params / total_params) * 100
    vpt_pct = (vpt_params / total_params) * 100
    trainable_pct = (trainable_params / total_params) * 100
    
    print(f"\n📈 Parameter Percentages:")
    print(f"   Head parameters: {head_pct:.3f}% of total")
    print(f"   VPT parameters: {vpt_pct:.3f}% of total")
    print(f"   Trainable (head + VPT): {trainable_pct:.3f}% of total")
    
    return {
        'total': total_params,
        'head': head_params,
        'vpt': vpt_params,
        'trainable': trainable_params
    }


if __name__ == "__main__":
    count_parameters()
