"""Patch-free runtime integration for stock Transformers 4.57.1 models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Optional

import torch
from torch import nn

from .module import MotionToken, fuse_motion_token

LOGGER = logging.getLogger(__name__)


def _find_conditional_generation_model(model: nn.Module) -> nn.Module:
    supported = {
        "Qwen3VLForConditionalGeneration",
        "Qwen2_5_VLForConditionalGeneration",
    }
    if model.__class__.__name__ in supported:
        return model
    for module in model.modules():
        if module.__class__.__name__ in supported:
            return module
    raise TypeError(
        "GMoT currently supports Qwen3VLForConditionalGeneration and "
        "Qwen2_5_VLForConditionalGeneration."
    )


def _grid_from_call(args: tuple, kwargs: dict) -> Optional[torch.Tensor]:
    grid_thw = kwargs.get("grid_thw")
    if grid_thw is None and len(args) > 1:
        grid_thw = args[1]
    return grid_thw


def _attach_qwen3_vl(model: nn.Module) -> nn.Module:
    vision = model.model.visual
    if getattr(vision, "_gmot_attached", False):
        return model

    vision.add_module("motion_token", MotionToken(vision.config.hidden_size))
    vision.register_parameter("motion_gate", nn.Parameter(torch.tensor(0.0)))
    vision._gmot_grid_thw = None

    def capture_grid(module, args, kwargs):
        module._gmot_grid_thw = _grid_from_call(args, kwargs)

    def inject_after_patch_embedding(_module, _args, patch_tokens):
        grid_thw = vision._gmot_grid_thw
        if grid_thw is None:
            return patch_tokens
        return fuse_motion_token(
            patch_tokens,
            grid_thw,
            vision.motion_token,
            vision.motion_gate,
        )

    handles = [
        vision.register_forward_pre_hook(capture_grid, with_kwargs=True),
        vision.patch_embed.register_forward_hook(inject_after_patch_embedding),
    ]
    vision._gmot_hook_handles = handles
    vision._gmot_attached = True
    model.config.enable_motion_token = True
    LOGGER.info("Attached GMoT to Qwen3-VL vision patch embeddings.")
    return model


def _attach_qwen2_5_vl(model: nn.Module) -> nn.Module:
    if getattr(model, "_gmot_attached", False):
        return model

    model.add_module("motion_token", MotionToken(model.config.hidden_size))
    model.register_parameter("motion_gate", nn.Parameter(torch.tensor(0.0)))

    def inject_after_vision(_module, args, kwargs, visual_embeddings):
        grid_thw = _grid_from_call(args, kwargs)
        if grid_thw is None:
            return visual_embeddings
        motion_grid = grid_thw.clone()
        motion_grid[:, 1] //= model.visual.spatial_merge_size
        motion_grid[:, 2] //= model.visual.spatial_merge_size
        return fuse_motion_token(
            visual_embeddings,
            motion_grid,
            model.motion_token,
            model.motion_gate,
        )

    model._gmot_hook_handles = [
        model.visual.register_forward_hook(inject_after_vision, with_kwargs=True)
    ]
    model._gmot_attached = True
    model.config.enable_motion_token = True
    LOGGER.info("Attached GMoT after the Qwen2.5-VL vision encoder.")
    return model


def attach_gmot(model: nn.Module) -> nn.Module:
    """Attach GMoT while leaving the installed Transformers package untouched."""
    target = _find_conditional_generation_model(model)
    if target.__class__.__name__ == "Qwen3VLForConditionalGeneration":
        _attach_qwen3_vl(target)
    else:
        _attach_qwen2_5_vl(target)
    return model


def gmot_parameter_names(model: nn.Module) -> Iterable[str]:
    """Return the GMoT parameter names visible to ms-swift/DeepSpeed."""
    for name, _parameter in model.named_parameters():
        if "motion_token" in name or "motion_gate" in name:
            yield name


def load_gmot_state_dict(model: nn.Module, path: str | Path) -> tuple[list[str], list[str]]:
    """Load a GMoT-containing state dict after :func:`attach_gmot`."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    incompatible = model.load_state_dict(payload, strict=False)
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)
