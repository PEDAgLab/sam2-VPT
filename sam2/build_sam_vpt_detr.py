# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os

import torch
from hydra import compose
from hydra.utils import instantiate
from omegaconf import OmegaConf

import sam2

# Check if the user is running Python from the parent directory of the sam2 repo
# (i.e. the directory where this repo is cloned into) -- this is not supported since
# it could shadow the sam2 package and cause issues.
if os.path.isdir(os.path.join(sam2.__path__[0], "sam2")):
    # If the user has "sam2/sam2" in their path, they are likey importing the repo itself
    # as "sam2" rather than importing the "sam2" python package (i.e. "sam2/sam2" directory).
    # This typically happens because the user is running Python from the parent directory
    # that contains the sam2 repo they cloned.
    raise RuntimeError(
        "You're likely running Python from the parent directory of the sam2 repository "
        "(i.e. the directory where https://github.com/facebookresearch/sam2 is cloned into). "
        "This is not supported since the `sam2` Python package could be shadowed by the "
        "repository name (the repository is also named `sam2` and contains the Python package "
        "in `sam2/sam2`). Please run Python from another directory (e.g. from the repo dir "
        "rather than its parent dir, or from your home directory) after installing SAM 2."
    )


HF_MODEL_ID_TO_FILENAMES = {
    "facebook/sam2-hiera-tiny": (
        "configs/sam2/sam2_hiera_t.yaml",
        "sam2_hiera_tiny.pt",
    ),
    "facebook/sam2-hiera-small": (
        "configs/sam2/sam2_hiera_s.yaml",
        "sam2_hiera_small.pt",
    ),
    "facebook/sam2-hiera-base-plus": (
        "configs/sam2/sam2_hiera_b+.yaml",
        "sam2_hiera_base_plus.pt",
    ),
    "facebook/sam2-hiera-large": (
        "configs/sam2/sam2_hiera_l.yaml",
        "sam2_hiera_large.pt",
    ),
    "facebook/sam2.1-hiera-tiny": (
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        "sam2.1_hiera_tiny.pt",
    ),
    "facebook/sam2.1-hiera-small": (
        "configs/sam2.1/sam2.1_hiera_s.yaml",
        "sam2.1_hiera_small.pt",
    ),
    "facebook/sam2.1-hiera-base-plus": (
        "configs/sam2.1/sam2.1_hiera_b+.yaml",
        "sam2.1_hiera_base_plus.pt",
    ),
    "facebook/sam2.1-hiera-large": (
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        "sam2.1_hiera_large.pt",
    ),
}


def build_sam2_vpt_detr(
    config_file,
    ckpt_path=None,
    device="cuda",
    mode="eval",
    hydra_overrides_extra=[],
    apply_postprocessing=True,
    vpt_enabled=False,
    auto_prompt_mode=False,
    detr_head_config=None,
    use_yaml_config=True,
    **kwargs,
):
    """
    Build SAM2 model with VPT backbone and DETRLight prompt generation.
    
    Args:
        config_file: Path to the configuration file
        ckpt_path: Path to the checkpoint file
        device: Device to load the model on
        mode: Model mode ('eval' or 'train')
        hydra_overrides_extra: Additional Hydra overrides
        apply_postprocessing: Whether to apply postprocessing
        vpt_enabled: Whether to enable VPT in the backbone
        auto_prompt_mode: Whether to use auto prompt mode (DETRLight) or manual mode
        detr_head_config: Configuration for DETRLight head
        **kwargs: Additional arguments
    """
    if apply_postprocessing:
        hydra_overrides_extra = hydra_overrides_extra.copy()
        hydra_overrides_extra += [
            # dynamically fall back to multi-mask if the single mask is not stable
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
        ]
    
    # Add VPT-specific overrides
    vpt_overrides = []
    if vpt_enabled:
        # Use VPT-enabled image encoder
        vpt_overrides.extend([
            "++model.image_encoder._target_=sam2.modeling.backbones.image_encoder_vpt.ImageEncoderVPT",
            "++model.image_encoder.trunk._target_=sam2.modeling.backbones.hiera_vpt.HieraVPT",
            "++model.image_encoder.trunk.vpt_enabled=true",
            "++model.image_encoder.trunk.vpt_num_tokens=16",  # Default VPT tokens
        ])
    
    # Add DETRLight-specific overrides
    detr_overrides = []
    if vpt_enabled or auto_prompt_mode:
        # Use the VPT+DETR predictor (even for VPT-only mode)
        detr_overrides.extend([
            "++model._target_=sam2.sam2_vpt_detr_predictor.SAM2VPTDETRPredictor",
            "++model.vpt_enabled=" + str(vpt_enabled).lower(),
            "++model.auto_prompt_mode=" + str(auto_prompt_mode).lower(),
        ])
        
        if auto_prompt_mode:
            # Configure DETRLight head only when auto prompt mode is enabled
            if use_yaml_config:
                # Use YAML configuration - no need to add overrides as they're already in the YAML
                pass
            else:
                # Use programmatic configuration
                if detr_head_config is None:
                    detr_head_config = {
                        'd_model': 256,
                        'num_queries': 100,
                        'num_decoder_layers': 6,
                        'num_prompt_tokens': 1,
                        'aux_loss': False,
                    }
                
                # Add DETRLight head configuration
                for key, value in detr_head_config.items():
                    detr_overrides.append(f"++model.detr_head.{key}={value}")
            
            # Add DETRLight head target if not using YAML config
            if not use_yaml_config:
                detr_overrides.append("++model.detr_head._target_=sam2.modeling.sam.detr_lite_prompt_head.DETRLitePromptHead")
    
    # Combine all overrides
    all_overrides = vpt_overrides + detr_overrides + hydra_overrides_extra
    
    # Read config and init model
    cfg = compose(config_name=config_file, overrides=all_overrides)
    OmegaConf.resolve(cfg)
    model = instantiate(cfg.model, _recursive_=True)
    
    # Load checkpoint with VPT-aware loading
    _load_checkpoint_vpt_detr(model, ckpt_path, vpt_enabled)
    
    model = model.to(device)
    if mode == "eval":
        model.eval()
    
    return model


def build_sam2_video_predictor_vpt_detr(
    config_file,
    ckpt_path=None,
    device="cuda",
    mode="eval",
    hydra_overrides_extra=[],
    apply_postprocessing=True,
    vos_optimized=False,
    vpt_enabled=False,
    auto_prompt_mode=False,
    detr_head_config=None,
    **kwargs,
):
    """
    Build SAM2 video predictor with VPT backbone and DETRLight prompt generation.
    """
    hydra_overrides = [
        "++model._target_=sam2.sam2_video_predictor.SAM2VideoPredictor",
    ]
    if vos_optimized:
        hydra_overrides = [
            "++model._target_=sam2.sam2_video_predictor.SAM2VideoPredictorVOS",
            "++model.compile_image_encoder=True",  # Let sam2_base handle this
        ]

    if apply_postprocessing:
        hydra_overrides_extra = hydra_overrides_extra.copy()
        hydra_overrides_extra += [
            # dynamically fall back to multi-mask if the single mask is not stable
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
            # the sigmoid mask logits on interacted frames with clicks in the memory encoder so that the encoded masks are exactly as what users see from clicking
            "++model.binarize_mask_from_pts_for_mem_enc=true",
            # fill small holes in the low-res masks up to `fill_hole_area` (before resizing them to the original video resolution)
            "++model.fill_hole_area=8",
        ]
    
    # Add VPT-specific overrides
    vpt_overrides = []
    if vpt_enabled:
        # Use VPT-enabled image encoder
        vpt_overrides.extend([
            "++model.image_encoder._target_=sam2.modeling.backbones.image_encoder_vpt.ImageEncoderVPT",
            "++model.image_encoder.trunk._target_=sam2.modeling.backbones.hiera_vpt.HieraVPT",
            "++model.image_encoder.trunk.vpt_enabled=true",
            "++model.image_encoder.trunk.vpt_num_tokens=16",  # Default VPT tokens
        ])
    
    # Add DETRLight-specific overrides for video
    detr_overrides = []
    if auto_prompt_mode:
        # For video, we might want to add DETRLight head to the video predictor
        # This would require extending the video predictor to support DETRLight
        logging.warning("Auto prompt mode with DETRLight is not yet fully supported for video predictors")
        
        if detr_head_config is None:
            detr_head_config = {
                'd_model': 256,
                'num_queries': 100,
                'num_decoder_layers': 6,
                'num_prompt_tokens': 1,
                'aux_loss': False,
            }
    
    # Combine all overrides
    all_overrides = hydra_overrides + vpt_overrides + detr_overrides + hydra_overrides_extra

    # Read config and init model
    cfg = compose(config_name=config_file, overrides=all_overrides)
    OmegaConf.resolve(cfg)
    model = instantiate(cfg.model, _recursive_=True)
    
    # Load checkpoint with VPT-aware loading
    _load_checkpoint_vpt_detr(model, ckpt_path, vpt_enabled)
    
    model = model.to(device)
    if mode == "eval":
        model.eval()
    
    return model


def _hf_download(model_id):
    from huggingface_hub import hf_hub_download

    config_name, checkpoint_name = HF_MODEL_ID_TO_FILENAMES[model_id]
    ckpt_path = hf_hub_download(repo_id=model_id, filename=checkpoint_name)
    return config_name, ckpt_path


def build_sam2_hf_vpt_detr(model_id, **kwargs):
    """
    Build SAM2 model with VPT and DETRLight from Hugging Face.
    """
    config_name, ckpt_path = _hf_download(model_id)
    return build_sam2_vpt_detr(
        config_file=config_name, 
        ckpt_path=ckpt_path, 
        **kwargs
    )


def build_sam2_video_predictor_hf_vpt_detr(model_id, **kwargs):
    """
    Build SAM2 video predictor with VPT and DETRLight from Hugging Face.
    """
    config_name, ckpt_path = _hf_download(model_id)
    return build_sam2_video_predictor_vpt_detr(
        config_file=config_name, 
        ckpt_path=ckpt_path, 
        **kwargs
    )


def _load_checkpoint_vpt_detr(model, ckpt_path, vpt_enabled):
    """
    Load checkpoint with VPT and DETRLight-aware parameter mapping.
    """
    if ckpt_path is not None:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
        
        # Check if this is a VPT+DETR model
        is_vpt_detr_model = (
            hasattr(model, 'vpt_enabled') and 
            hasattr(model, 'auto_prompt_mode') and
            hasattr(model, 'detr_head')
        )
        
        if is_vpt_detr_model:
            print("🔧 Loading checkpoint for VPT+DETR model...")
            
            # Handle VPT structure mismatch if VPT is enabled
            if vpt_enabled and hasattr(model, 'image_encoder') and hasattr(model.image_encoder, 'trunk'):
                new_sd = {}
                for key, value in sd.items():
                    if key.startswith("image_encoder.trunk.blocks."):
                        # Parse the block structure
                        parts = key.split(".")
                        block_idx = parts[3]
                        param_name = ".".join(parts[4:])
                        
                        # Map original parameters to both structures
                        base_block_key = f"image_encoder.trunk.blocks.{block_idx}.base_block.{param_name}"
                        new_sd[base_block_key] = value
                        
                        # For attention parameters, also map to wrapper structure
                        if param_name.startswith("attn."):
                            wrapper_param_name = param_name.replace("attn.", "attn.base_attention.", 1)
                            wrapper_key = f"image_encoder.trunk.blocks.{block_idx}.{wrapper_param_name}"
                            new_sd[wrapper_key] = value
                    else:
                        # Non-trunk parameters remain unchanged
                        new_sd[key] = value
                
                sd = new_sd
            
            # Load with strict=False to allow missing VPT and DETRLight parameters
            missing_keys, unexpected_keys = model.load_state_dict(sd, strict=False)
            
            if missing_keys:
                # Filter out VPT and DETRLight-specific missing keys
                vpt_detr_missing_keys = [
                    k for k in missing_keys 
                    if 'prompts' in k or 'kv_prompts' in k or 'detr_head' in k
                ]
                other_missing_keys = [k for k in missing_keys if k not in vpt_detr_missing_keys]
                
                if other_missing_keys:
                    logging.error(f"Non-VPT/DETR missing keys: {other_missing_keys}")
                    raise RuntimeError(f"Failed to load non-VPT/DETR parameters: {other_missing_keys}")
                else:
                    logging.info(f"VPT/DETR parameters will be initialized: {vpt_detr_missing_keys}")
            
            if unexpected_keys:
                logging.warning(f"Unexpected keys (will be ignored): {unexpected_keys}")
        else:
            # Standard loading for non-VPT/DETR models
            missing_keys, unexpected_keys = model.load_state_dict(sd)
            if missing_keys:
                logging.error(missing_keys)
                raise RuntimeError()
            if unexpected_keys:
                logging.error(unexpected_keys)
                raise RuntimeError()
        
        logging.info("Loaded checkpoint successfully")


# Convenience functions for different configurations
def build_sam2_vpt_only(
    config_file,
    ckpt_path=None,
    device="cuda",
    mode="eval",
    **kwargs,
):
    """
    Build SAM2 with VPT enabled but manual prompt mode (no DETRLight).
    """
    kwargs['vpt_enabled'] = True
    kwargs['auto_prompt_mode'] = False
    return build_sam2_vpt_detr(
        config_file=config_file,
        ckpt_path=ckpt_path,
        device=device,
        mode=mode,
        **kwargs,
    )


def build_sam2_detr_only(
    config_file,
    ckpt_path=None,
    device="cuda",
    mode="eval",
    detr_head_config=None,
    **kwargs,
):
    """
    Build SAM2 with DETRLight enabled but no VPT (standard backbone).
    """
    kwargs['vpt_enabled'] = False
    kwargs['auto_prompt_mode'] = True
    if detr_head_config is not None:
        kwargs['detr_head_config'] = detr_head_config
    return build_sam2_vpt_detr(
        config_file=config_file,
        ckpt_path=ckpt_path,
        device=device,
        mode=mode,
        **kwargs,
    )


def build_sam2_vpt_detr_full(
    config_file,
    ckpt_path=None,
    device="cuda",
    mode="eval",
    detr_head_config=None,
    **kwargs,
):
    """
    Build SAM2 with both VPT and DETRLight enabled.
    """
    kwargs['vpt_enabled'] = True
    kwargs['auto_prompt_mode'] = True
    if detr_head_config is not None:
        kwargs['detr_head_config'] = detr_head_config
    return build_sam2_vpt_detr(
        config_file=config_file,
        ckpt_path=ckpt_path,
        device=device,
        mode=mode,
        **kwargs,
    )


# Also provide the original functions for backward compatibility
def build_sam2(
    config_file,
    ckpt_path=None,
    device="cuda",
    mode="eval",
    hydra_overrides_extra=[],
    apply_postprocessing=True,
    **kwargs,
):
    """
    Original build_sam2 function for backward compatibility.
    """
    if apply_postprocessing:
        hydra_overrides_extra = hydra_overrides_extra.copy()
        hydra_overrides_extra += [
            # dynamically fall back to multi-mask if the single mask is not stable
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
        ]
    # Read config and init model
    cfg = compose(config_name=config_file, overrides=hydra_overrides_extra)
    OmegaConf.resolve(cfg)
    model = instantiate(cfg.model, _recursive_=True)
    _load_checkpoint_original(model, ckpt_path)
    model = model.to(device)
    if mode == "eval":
        model.eval()
    return model


def _load_checkpoint_original(model, ckpt_path):
    """
    Original checkpoint loading function for backward compatibility.
    """
    if ckpt_path is not None:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
        missing_keys, unexpected_keys = model.load_state_dict(sd)
        if missing_keys:
            logging.error(missing_keys)
            raise RuntimeError()
        if unexpected_keys:
            logging.error(unexpected_keys)
            raise RuntimeError()
        logging.info("Loaded checkpoint successfully")
