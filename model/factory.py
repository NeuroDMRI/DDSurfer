"""Backbone factory for DDSurfer++ ResEnc-L 3D encoder-decoder models."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch.nn as nn

from .resenc_l import ResEncLUNet, load_nnfoundation_cnn_dmri

BACKBONE_REGISTRY = {
    "B0_resenc_l_scratch": "ResEnc-L 3D UNet random initialization on 6-channel dMRI",
    "B1_nnfoundation_cnn": "ResEnc-L 3D UNet (nnFoundationCNN-compatible layout)",
    "B2_ssl3d_resenc_l": "ResEnc-L 3D UNet (SSL3D-compatible layout)",
}


def build_omni_backbone(
    name: str = "B1_nnfoundation_cnn",
    in_channels: int = 6,
    pretrained_path: Optional[Union[str, Path]] = None,
    load_decoder: bool = True,
    grad_checkpointing: bool = False,
    stem_mode: str = "fa_anchor_zero_extra",
    allow_missing_pretrained: bool = True,
) -> Tuple[nn.Module, Dict[str, object]]:
    """Build the 3D ResEnc-L backbone for multi-channel diffusion MRI."""
    key = name.strip()
    meta: Dict[str, object] = {"backbone_name": key, "in_channels": int(in_channels)}

    if key in ("B0_resenc_l_scratch", "resenc_l", "resenc_l_scratch"):
        model = ResEncLUNet(in_channels=int(in_channels), grad_checkpointing=grad_checkpointing)
        meta.update({"init": "random", "unique_params": model.unique_parameter_count()})
        return model, meta

    if key in ("B1_nnfoundation_cnn", "nnfoundation_cnn", "B2_ssl3d_resenc_l", "ssl3d_resenc_l"):
        ckpt = Path(pretrained_path) if pretrained_path else None
        if ckpt is None or not ckpt.exists():
            if allow_missing_pretrained:
                model = ResEncLUNet(in_channels=int(in_channels), grad_checkpointing=grad_checkpointing)
                meta.update({"init": "random", "unique_params": model.unique_parameter_count()})
                return model, meta
            raise FileNotFoundError(
                f"Pretrained backbone checkpoint required for '{key}'; pass pretrained_path or load a full model checkpoint."
            )
        model, report = load_nnfoundation_cnn_dmri(
            ckpt,
            in_channels=int(in_channels),
            load_decoder=load_decoder,
            grad_checkpointing=grad_checkpointing,
            stem_mode=stem_mode,
        )
        meta.update({"init": key, **report})
        return model, meta

    raise ValueError(f"Unknown backbone '{name}'. Available: {list(BACKBONE_REGISTRY)}")
