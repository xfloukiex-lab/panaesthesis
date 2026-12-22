"""Optional raw-only analysis. These routines neither load measurements nor change the model."""

import torch

from .access import Edit, parameter


def raw_rank(before, after):
    if not before or set(before) != set(after):
        raise ValueError("mismatched sites")
    scores = {}
    for k in before:
        a, b = before[k].double(), after[k].double()
        if a.shape != b.shape or a.numel() == 0:
            raise ValueError("unmatched windows")
        score = (a - b).square().mean().sqrt() / (
            (a.square().mean() + b.square().mean()) * 0.5
        ).sqrt().clamp_min(1e-20)
        if not torch.isfinite(score):
            raise ValueError("invalid reading")
        scores[k] = float(score)
    return sorted(scores.items(), key=lambda r: -r[1])


def suppress_contribution(scope, module, x, columns=1, strength=1.0):
    """Test perturbation of a dense projection. Largest input-scaled column norms first."""
    if not torch.isfinite(torch.tensor(strength)):
        raise ValueError("finite strength required")
    w = scope.read(parameter(module + ".weight"))
    if w.ndim != 2 or x.shape != (w.shape[1],) or not 1 <= columns <= w.shape[1]:
        raise ValueError("wrong shape or budget")
    scores = w.float().norm(dim=0) * x.float().abs()
    ids = scores.argsort(descending=True, stable=True)[:columns]
    site = parameter(module + ".weight", (slice(None), ids))
    return Edit(
        site, ((1 - strength) * w[:, ids].float()).to(w), "activation times column norm"
    )
