#!/usr/bin/env python3
"""Small CPU-only verification for the released GMoT core."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

import torch

from gmot import MotionToken, fuse_motion_token


def main() -> None:
    torch.manual_seed(7)
    hidden_size = 16
    grid_thw = torch.tensor([[3, 2, 2], [2, 1, 3]])
    patch_tokens = torch.randn(int(grid_thw.prod(dim=1).sum()), hidden_size, requires_grad=True)
    module = MotionToken(hidden_size)
    gate = torch.nn.Parameter(torch.tensor(0.0))

    output = fuse_motion_token(patch_tokens, grid_thw, module, gate)
    assert output.shape == patch_tokens.shape
    output.square().mean().backward()
    assert module.scorer.score.weight.grad is not None
    assert gate.grad is not None
    print("GMoT verification passed:", tuple(output.shape))


if __name__ == "__main__":
    main()
