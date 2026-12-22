"""Compare proposed repairs on aligned probes without changing the proposals."""

import torch


def disagreement(predictions):
    y = torch.as_tensor(predictions)
    if y.ndim == 2:
        y = y.unsqueeze(-1)
    if (
        y.ndim != 3
        or min(y.shape) < 1
        or len(y) < 2
        or not y.is_floating_point()
        or not torch.isfinite(y).all()
    ):
        raise ValueError("need finite [alternatives, probes, outputs]")
    spread = torch.zeros(y.size(1), device=y.device, dtype=torch.float64)
    for i in range(1, len(y)):
        d = (y[i].double() - y[:i].double()).norm(dim=-1).amax(0)
        spread = torch.maximum(spread, d)
    return int(spread.argmax()), spread


def pair(predictions):
    """For outputs with meaningful zero, also challenge high common magnitude."""
    y = torch.as_tensor(predictions)
    if y.ndim != 2 or y.shape[1] < 2:
        raise ValueError("two scalar probes required")
    i, _ = disagreement(y)
    shared = torch.maximum(y.amin(0), -y.amax(0))
    shared[i] = -torch.inf
    return [i, int(shared.argmax())]


def veto(values, reference, tolerance, feasible):
    """Return first admissible proposal, or None. References only used as vetoes."""
    y = torch.as_tensor(values, dtype=torch.float64)
    truth = torch.as_tensor(reference, dtype=y.dtype, device=y.device)
    if (
        y.ndim < 1
        or truth.numel() == 0
        or truth.shape != y.shape[1:]
        or len(feasible) != len(y)
        or not torch.isfinite(truth).all()
        or not 0 < tolerance < float("inf")
    ):
        raise ValueError("shape, measurement or tolerance")
    for i, v in enumerate(y):
        if feasible[i] and bool(((v - truth).abs() < tolerance).all()):
            return i
    return None
