"""Classifier-free guidance helpers."""
from __future__ import annotations

import torch


def drop_conditions(present: torch.Tensor, p_uncond: float, p_field: float, generator=None) -> torch.Tensor:
    """Training-time condition dropout.

    With prob ``p_uncond`` drop *all* conditions of a sample (learns the unconditional
    model used by CFG); independently drop each remaining field with prob ``p_field``.
    """
    B, F = present.shape
    dev = present.device
    drop_all = torch.rand(B, 1, device=dev, generator=generator) < p_uncond
    drop_f = torch.rand(B, F, device=dev, generator=generator) < p_field
    return present & ~drop_all & ~drop_f


def guide(cond: torch.Tensor, uncond: torch.Tensor, w: float) -> torch.Tensor:
    """out = uncond + w * (cond - uncond). w=1 -> conditional, w=0 -> unconditional."""
    return uncond + w * (cond - uncond)


def null_like(present: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(present)
