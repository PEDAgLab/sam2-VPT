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


def build_sam2_vpt(
    config_file,
    ckpt_path=None,
    device="cuda",
    mode="eval",
    hydra_overrides_extra=[],
    apply_postprocessing=True,
    **kwargs,
):
    """
    Build SAM2 model with VPT support.
    This function handles the checkpoint loading for VPT-enabled models.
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
    
    # Load checkpoint with VPT-aware loading
    _load_checkpoint_vpt(model, ckpt_path)
    
    model = model.to(device)
    if mode == "eval":
        model.eval()
    return model


def build_sam2_video_predictor_vpt(
    config_file,
    ckpt_path=None,
    device="cuda",
    mode="eval",
    hydra_overrides_extra=[],
    apply_postprocessing=True,
    vos_optimized=False,
    **kwargs,
):
    """
    Build SAM2 video predictor with VPT support.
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
    hydra_overrides.extend(hydra_overrides_extra)

    # Read config and init model
    cfg = compose(config_name=config_file, overrides=hydra_overrides)
    OmegaConf.resolve(cfg)
    model = instantiate(cfg.model, _recursive_=True)
    
    # Load checkpoint with VPT-aware loading
    _load_checkpoint_vpt(model, ckpt_path)
    
    model = model.to(device)
    if mode == "eval":
        model.eval()
    return model


def _hf_download(model_id):
    from huggingface_hub import hf_hub_download

    config_name, checkpoint_name = HF_MODEL_ID_TO_FILENAMES[model_id]
    ckpt_path = hf_hub_download(repo_id=model_id, filename=checkpoint_name)
    return config_name, ckpt_path


def build_sam2_hf_vpt(model_id, **kwargs):
    """
    Build SAM2 model with VPT support from Hugging Face.
    """
    config_name, ckpt_path = _hf_download(model_id)
    return build_sam2_vpt(config_file=config_name, ckpt_path=ckpt_path, **kwargs)


def build_sam2_video_predictor_hf_vpt(model_id, **kwargs):
    """
    Build SAM2 video predictor with VPT support from Hugging Face.
    """
    config_name, ckpt_path = _hf_download(model_id)
    return build_sam2_video_predictor_vpt(
        config_file=config_name, ckpt_path=ckpt_path, **kwargs
    )


def _load_checkpoint_vpt(model, ckpt_path):
    """
    Load checkpoint with VPT-aware parameter mapping.
    This function handles the structure mismatch between original SAM2 checkpoints
    and VPT-enabled models.
    """
    if ckpt_path is not None:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
        
        # Check if this is a VPT model by looking for VPT-specific attributes
        is_vpt_model = hasattr(model, 'image_encoder') and hasattr(model.image_encoder, 'trunk') and hasattr(model.image_encoder.trunk, 'vpt_enabled')
        
        if is_vpt_model and model.image_encoder.trunk.vpt_enabled:
            # For VPT-enabled models, we need to handle the structure mismatch
            # The checkpoint has the original structure, but the model has the wrapped structure
            print("🔧 Loading checkpoint for VPT-enabled model...")
            
            # Create a mapping from original structure to both base_block and wrapper structures
            new_sd = {}
            for key, value in sd.items():
                if key.startswith("image_encoder.trunk.blocks."):
                    # Parse the block structure
                    parts = key.split(".")
                    block_idx = parts[3]
                    param_name = ".".join(parts[4:])  # Include the full parameter path
                    
                    # Map original parameters to both structures:
                    # 1. Base block structure: image_encoder.trunk.blocks.0.base_block.norm1.weight
                    # 2. Wrapper structure: image_encoder.trunk.blocks.0.attn.base_attention.qkv.weight
                    base_block_key = f"image_encoder.trunk.blocks.{block_idx}.base_block.{param_name}"
                    new_sd[base_block_key] = value
                    
                    # For attention parameters, also map to wrapper structure
                    if param_name.startswith("attn."):
                        # The checkpoint has: image_encoder.trunk.blocks.0.attn.qkv.weight
                        # The wrapper expects: image_encoder.trunk.blocks.0.attn.base_attention.qkv.weight
                        wrapper_param_name = param_name.replace("attn.", "attn.base_attention.", 1)
                        wrapper_key = f"image_encoder.trunk.blocks.{block_idx}.{wrapper_param_name}"
                        new_sd[wrapper_key] = value
                else:
                    # Non-trunk parameters remain unchanged
                    new_sd[key] = value
            
            # Use the mapped state dict
            sd = new_sd
            
            # Load with strict=False to allow missing VPT parameters
            missing_keys, unexpected_keys = model.load_state_dict(new_sd, strict=False)
            
            if missing_keys:
                # Filter out VPT-specific missing keys
                vpt_missing_keys = [k for k in missing_keys if 'prompts' in k or 'kv_prompts' in k]
                non_vpt_missing_keys = [k for k in missing_keys if k not in vpt_missing_keys]
                
                if non_vpt_missing_keys:
                    logging.error(f"Non-VPT missing keys: {non_vpt_missing_keys}")
                    raise RuntimeError(f"Failed to load non-VPT parameters: {non_vpt_missing_keys}")
                else:
                    logging.info(f"VPT parameters will be initialized: {vpt_missing_keys}")
            
            if unexpected_keys:
                logging.warning(f"Unexpected keys (will be ignored): {unexpected_keys}")
        else:
            # Standard loading for non-VPT models
            missing_keys, unexpected_keys = model.load_state_dict(sd)
            if missing_keys:
                logging.error(missing_keys)
                raise RuntimeError()
            if unexpected_keys:
                logging.error(unexpected_keys)
                raise RuntimeError()
        
        logging.info("Loaded checkpoint successfully")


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
