"""Attach supplied low-rank factors to a live dense Linear. No optimizer, file writes or change to the base."""

from contextlib import contextmanager

import torch


def _factors(layer, A, B, scale):
    if (
        not isinstance(layer, torch.nn.Linear)
        or A.ndim != 2
        or B.ndim != 2
        or A.size(0) == 0
        or B.shape != (layer.out_features, A.size(0))
        or A.size(1) != layer.in_features
    ):
        raise ValueError("incompatible low-rank factors")
    a = A.detach().to(layer.weight.device, torch.float32, copy=True)
    b = B.detach().to(layer.weight.device, torch.float32, copy=True)
    s = float(scale)
    if not all(torch.isfinite(t).all() for t in (a, b, torch.tensor(s))):
        raise ValueError("nonfinite factor or scale")
    return a, b, s


def _updated(x, y, a, b, scale):
    if not scale:
        return y
    out = (y.float() + scale * ((x.float() @ a.T) @ b.T)).to(y)
    if not torch.isfinite(out).all():
        raise ValueError("nonfinite attachment output")
    return out


@contextmanager
def attach(scope, site, A, B, scale=1.0):
    """Add scale * B @ A at a dense layer for the duration of this context."""
    layer = scope.modules[site]
    a, b, scale = _factors(layer, A, B, scale)

    def apply(mod, args, y):
        return _updated(args[0], y, a, b, scale)

    h = layer.register_forward_hook(apply)
    try:
        yield
    finally:
        h.remove()


@contextmanager
def attach_rows(scope, site, groups):
    """Disjoint groups of batch indices and (A, B, scale) for paired inference."""
    layer = scope.modules[site]
    if not isinstance(layer, torch.nn.Linear):
        raise TypeError("expected Linear")
    active = []
    used = set()
    for rows, A, B, scale in groups:
        ix = list(rows)
        if (
            not ix
            or any(type(i) is not int or i < 0 for i in ix)
            or len(set(ix)) != len(ix)
            or used.intersection(ix)
        ):
            raise ValueError("invalid rows")
        used.update(ix)
        active.append((ix, *_factors(layer, A, B, scale)))

    def apply(mod, args, y):
        if y.ndim < 2 or (used and max(used) >= len(y)):
            raise IndexError("batch")
        out = y.clone()
        for ix, a, b, s in active:
            if s:
                out[ix] = _updated(args[0][ix], y[ix], a, b, s)
        return out

    h = layer.register_forward_hook(apply)
    try:
        yield
    finally:
        h.remove()
