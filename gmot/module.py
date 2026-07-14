"""Core GMoT layers.

The implementation follows the module used for the paper experiments. Given
patch tokens grouped by ``grid_thw``, GMoT first pools each frame spatially,
then summarizes signed and absolute adjacent-frame differences into one motion
token per video. The token is broadcast back to the corresponding patch tokens
through a learnable scalar gate, without changing sequence length.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class SpatialScorer(nn.Module):
    """Learn a spatial weighting over the patch tokens of each frame."""

    def __init__(self, hidden_size: int, temperature: float = 1.0, dropout_p: float = 0.0):
        super().__init__()
        self.score = nn.Linear(hidden_size, 1)
        self.temperature = temperature
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool ``[time, spatial, hidden]`` tokens into ``[time, hidden]``."""
        scores = self.score(tokens).squeeze(-1) / self.temperature
        weights = self.dropout(torch.softmax(scores, dim=-1))
        return torch.einsum("ts,tsh->th", weights, tokens)


class MotionToken(nn.Module):
    """Produce one compact motion token for every item in a packed batch."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.scorer = SpatialScorer(hidden_size)
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.proj = nn.Linear(hidden_size * 2, hidden_size)

    def forward(
        self,
        patch_tokens: Optional[torch.Tensor],
        grid_thw: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if patch_tokens is None or patch_tokens.dim() != 2:
            return None
        if grid_thw is None or grid_thw.dim() != 2:
            return None

        hidden_size = patch_tokens.shape[1]
        lengths = grid_thw.prod(dim=1).long()
        if int(lengths.sum()) != patch_tokens.shape[0]:
            raise RuntimeError(
                f"Packed token length mismatch: grid={int(lengths.sum())}, "
                f"tokens={patch_tokens.shape[0]}"
            )

        chunks = torch.split(patch_tokens, lengths.tolist(), dim=0)
        features = []
        for tokens, (time, height, width) in zip(chunks, grid_thw.tolist()):
            time, height, width = int(time), int(height), int(width)
            spatial = height * width
            if time < 2 or tokens.numel() == 0:
                features.append(
                    torch.zeros(
                        hidden_size * 2,
                        device=patch_tokens.device,
                        dtype=patch_tokens.dtype,
                    )
                )
                continue

            frame_tokens = tokens[: time * spatial].view(time, spatial, hidden_size)
            frame_features = self.scorer(frame_tokens)
            differences = frame_features[1:] - frame_features[:-1]
            signed_motion = differences.mean(dim=0)
            motion_magnitude = differences.abs().mean(dim=0)
            features.append(torch.cat([signed_motion, motion_magnitude], dim=0))

        features = self.norm(torch.stack(features, dim=0))
        return self.proj(features)


def fuse_motion_token(
    patch_tokens: torch.Tensor,
    grid_thw: torch.Tensor,
    motion_tokenizer: MotionToken,
    gate_parameter: nn.Parameter,
) -> torch.Tensor:
    """Broadcast and gated-add one motion token to each packed patch sequence."""
    motion_tokens = motion_tokenizer(patch_tokens.detach(), grid_thw)
    if motion_tokens is None:
        return patch_tokens

    gate = torch.sigmoid(gate_parameter).to(
        dtype=patch_tokens.dtype,
        device=patch_tokens.device,
    )
    lengths = grid_thw.prod(dim=1).long().to(patch_tokens.device)
    expanded = torch.repeat_interleave(
        motion_tokens.to(dtype=patch_tokens.dtype),
        lengths,
        dim=0,
    )
    if expanded.shape != patch_tokens.shape:
        raise RuntimeError(
            f"Expanded motion shape {tuple(expanded.shape)} does not match "
            f"patch shape {tuple(patch_tokens.shape)}"
        )
    return patch_tokens + gate * expanded
