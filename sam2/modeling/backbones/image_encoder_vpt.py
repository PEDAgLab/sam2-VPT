# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from sam2.modeling.backbones.image_encoder import ImageEncoder, FpnNeck
from sam2.modeling.backbones.hiera_vpt import HieraVPT


class ImageEncoderVPT(ImageEncoder):
    """
    VPT-enabled image encoder that wraps HieraVPT trunk with FPN neck.
    """
    
    def __init__(
        self,
        trunk: HieraVPT,
        neck: FpnNeck,
        scalp: int = 0,
    ):
        super().__init__(trunk=trunk, neck=neck, scalp=scalp)
        
        # Store VPT state
        self.vpt_enabled = trunk.vpt_enabled
        self.vpt_num_tokens = trunk.vpt_num_tokens
    
    def enable_vpt(self, num_prompts: int = 16) -> None:
        """Enable VPT in the trunk."""
        self.trunk.enable_vpt(num_prompts)
        self.vpt_enabled = True
        self.vpt_num_tokens = num_prompts
    
    def disable_vpt(self) -> None:
        """Disable VPT in the trunk."""
        self.trunk.disable_vpt()
        self.vpt_enabled = False
        self.vpt_num_tokens = 0
    
    def get_vpt_parameters(self) -> List[nn.Parameter]:
        """Get VPT parameters from the trunk."""
        if hasattr(self.trunk, 'get_vpt_parameters'):
            return self.trunk.get_vpt_parameters()
        return []
    
    def freeze_backbone(self) -> None:
        """Freeze backbone parameters (keep VPT parameters trainable)."""
        if hasattr(self.trunk, 'freeze_backbone'):
            self.trunk.freeze_backbone()
        else:
            # Manual freezing
            for param in self.trunk.parameters():
                param.requires_grad = False
            # Unfreeze VPT parameters
            for param in self.get_vpt_parameters():
                param.requires_grad = True

