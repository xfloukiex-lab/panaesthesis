"""Inference-only comparison at the original batch width, avoiding shape-dependent Linear dispatch."""

from contextlib import contextmanager

import torch

from .access import parameter


@contextmanager
def compare_linear(knife, site, groups):
    """Map distinct row sets to an Edit, RankOne or None (recompute control)."""
    from .access import Edit, Hodotome
    from .keyed import RankOne

    if not isinstance(knife, Hodotome) or site != parameter(site.module + ".weight"):
        raise ValueError("full Linear weight required")
    layer = knife.scope.modules[site.module]
    if not isinstance(layer, torch.nn.Linear):
        raise TypeError("requires Linear")
    used = set()
    fixed = []
    for rows, e in groups:
        rows = list(rows)
        if (
            not rows
            or any(type(i) is not int or i < 0 for i in rows)
            or used.intersection(rows)
            or len(set(rows)) != len(rows)
        ):
            raise ValueError("invalid or overlapping rows")
        used.update(rows)
        if isinstance(e, Edit):
            if (
                e.site != site
                or e.value.shape != layer.weight.shape
                or e.value.dtype != layer.weight.dtype
                or not torch.isfinite(e.value).all()
            ):
                raise ValueError("wrong edit")
        elif isinstance(e, RankOne):
            if (
                e.module != site.module
                or e.A.shape != (1, layer.in_features)
                or e.B.shape != (layer.out_features, 1)
                or not all(torch.isfinite(a).all() for a in (e.A, e.B))
            ):
                raise ValueError("wrong factors")
        elif e is not None:
            raise TypeError("unknown treatment")
        fixed.append((rows, e))
    if not used:
        raise ValueError("empty groups")
    report = {"calls": 0}

    def hook(m, args, y):
        if y.ndim < 2 or max(used) >= len(y):
            raise IndexError("batch")
        x = args[0]
        out = y.clone()
        for rows, e in fixed:
            if isinstance(e, RankOne):
                z = (y[rows].float() + ((x[rows].float() @ e.A.T) @ e.B.T)).to(y)
            else:
                z = torch.nn.functional.linear(x, m.weight if e is None else e.value, m.bias)[
                    rows
                ]
                if e is None and not torch.equal(z, y[rows]):
                    raise RuntimeError("identity drift")
            out[rows] = z
        report["calls"] += 1
        return out

    h = layer.register_forward_hook(hook)
    try:
        yield report
    finally:
        h.remove()
