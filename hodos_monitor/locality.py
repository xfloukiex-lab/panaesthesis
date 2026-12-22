"""Audit an analytical Linear update across actual sequence positions, before installation."""

import torch

from .keyed import RankOne, interpolate


def _valid(keys, mask):
    if keys.ndim != 3 or keys.shape[:2] != mask.shape or mask.dtype != torch.bool:
        raise ValueError("need batch,time,feature keys and matching Boolean mask")
    if not len(keys) or not mask.any(1).all() or not torch.isfinite(keys[mask]).all():
        raise ValueError("empty sequence or invalid keys")


def protect_sequence(scope, site, key, change, keys, mask, min_fraction=0.1):
    """Protect the selected tokens. Exact in real arithmetic only. Check the cast separately."""
    _valid(keys, mask)
    if keys.shape[-1] != key.numel():
        raise ValueError("feature size")
    return interpolate(scope, site, key, change, keys[mask], min_fraction)


@torch.no_grad()
def exposure(plan, keys, mask):
    """Measure the multiplier of B for each key. Only valid for unmerged factors."""
    _valid(keys, mask)
    if not isinstance(plan, RankOne) or plan.A.shape != (1, keys.shape[-1]):
        raise ValueError("incompatible map")
    a = (keys.float() @ plan.A.T).squeeze(-1).masked_fill(~mask, 0)
    if not torch.isfinite(a).all():
        raise ValueError("nonfinite response")
    peak = a.abs().masked_fill(~mask, -1).max(1)
    return dict(coefficients=a, peak=peak.values, position=peak.indices)
