"""Estimate and remove a nuisance subspace given *trusted* pairs. CPU dense entry layers."""

from contextlib import contextmanager

import torch
from torch import nn

from .access import Edit, Site, instruments, parameter
from .coupled import apply_all
from .discovery import require
from .live_controls import _install


@torch.no_grad()
def invariant_edit(m, x, twin, limit=4, rtol=1.0e-5, *, columns=None):
    require(
        not m.training
        and x.ndim == 2
        and x.shape == twin.shape
        and x.device.type == "cpu"
        and len(x) > limit,
        "paired eval inputs",
    )
    diff = twin.double() - x.double()
    require(torch.isfinite(diff).all() and diff.norm() > 1.0e-6, "empty or nonfinite contrast")
    _, d, v = torch.linalg.svd(diff, full_matrices=False)
    rank = int((d > d[0] * rtol).sum())
    require(0 < rank <= limit and rank < x.size(1), "no compact nuisance")
    V = v[:rank]
    s, k, _ = instruments(m)
    targets = {
        n: Site(n, (), "in.0")
        for n, layer in m.named_modules()
        if n and type(layer) is nn.Linear
    }
    with s.observe(targets) as h:
        before = m(x)
    require(isinstance(before, torch.Tensor) and torch.isfinite(before).all(), "tensor output")
    chosen = None
    if columns is not None:
        chosen = list(columns)
        require(
            before.ndim == 2
            and chosen
            and len(set(chosen)) == len(chosen)
            and all(type(i) is int and 0 <= i < before.size(1) for i in chosen),
            "columns",
        )
        keep = [i for i in range(before.size(1)) if i not in chosen]
        twin_before = m(twin)
    edits = []
    ptrs = [
        w.untyped_storage().data_ptr() for _, w in m.named_parameters(remove_duplicate=False)
    ]
    for n, b in h.items():
        if not any(torch.equal(a, x) for a in b):
            continue
        if chosen is not None:
            with k.cut(Site(n)):
                trial = m(x)
            if torch.equal(trial[:, chosen], before[:, chosen]):
                continue
            require(torch.equal(trial[:, keep], before[:, keep]), "shared protected consumer")
        mod = m.get_submodule(n)
        require(
            len(b) == 1 and ptrs.count(mod.weight.untyped_storage().data_ptr()) == 1,
            "shared consumer",
        )
        site = parameter(n + ".weight")
        w = s.read(site)
        edits.append(
            Edit(site, (w.double() - (w.double() @ V.T) @ V).to(w), "paired invariance")
        )
    require(bool(edits), "no direct consumer")
    with apply_all(k, edits):
        a, b = m(x), m(twin)
        if chosen is not None:
            require(
                torch.equal(a[:, keep], before[:, keep])
                and torch.equal(b[:, keep], twin_before[:, keep]),
                "protected interference",
            )
            a, b = a[:, chosen], b[:, chosen]
        require(
            torch.isfinite(a).all() and torch.allclose(a, b, atol=1.0e-4, rtol=1.0e-4),
            "uncovered dependency",
        )
    require(torch.equal(m(x), before), "restoration")
    return edits, V, d


@contextmanager
def block_subspace(guard, site, basis, condition):
    """Block orthonormal signal directions on selected batch rows only, on a live call."""
    require(site.signal in ("in.0", "out") and not site.index, "whole tensor signal only")
    v = basis.detach().clone().double()
    require(
        v.ndim == 2
        and v.size(0) > 0
        and torch.allclose(
            v @ v.T, torch.eye(len(v), device=v.device, dtype=v.dtype), atol=1.0e-6
        ),
        "basis",
    )
    events = []

    def block(t, idx):
        require(
            t.ndim == 2
            and t.is_floating_point()
            and t.size(1) == v.size(1)
            and t.device == v.device,
            "shape or device",
        )
        mask = condition(t.detach().clone())
        require(
            isinstance(mask, torch.Tensor)
            and mask.shape == (len(t),)
            and mask.dtype == torch.bool
            and mask.device == t.device,
            "row condition",
        )
        events.append(int(mask.sum()))
        if not mask.any():
            return t
        out = t.clone()
        a = t[mask].double()
        out[mask] = (a - (a @ v.T) @ v).to(t)
        require(torch.isfinite(out[mask]).all(), "overflow")
        return out

    h = _install(guard.scope, site, block)
    try:
        yield events
    finally:
        h.remove()


@torch.no_grad()
def calibrated_gain(m, x, twin, unlabeled, columns, *, gain_invariant=False):
    """Requires an external contract that positive scale preserves requested labels.
    Use only unlabeled observations to estimate how far deployment extends beyond calibration.
    """
    require(gain_invariant is True, "trusted scale invariance required")
    require(
        unlabeled.ndim == 2 and unlabeled.size(1) == x.size(1) and len(unlabeled) >= 32,
        "range sample",
    )
    edits, v, _ = invariant_edit(m, x, twin, columns=columns)

    def span(a):
        z = a.double()
        return torch.quantile((z - (z @ v.T) @ v).norm(dim=1), 0.9)

    gain = float(span(x) / span(unlabeled))
    require(0 < gain < 1 and torch.isfinite(torch.tensor(gain)), "no supported range expansion")
    s, k, _ = instruments(m)
    combined = []
    scale = []
    for e in edits:
        combined.append(Edit(e.site, gain * e.value, "contract projected input range"))
        scale.append(Edit(e.site, gain * s.read(e.site), "contract input range"))
    base = m(unlabeled)
    keep = [i for i in range(base.size(1)) if i not in columns]
    for p in (combined, scale):
        with apply_all(k, p):
            z = m(unlabeled)
            require(
                torch.isfinite(z).all() and torch.equal(base[:, keep], z[:, keep]),
                "protected interference",
            )
    require(torch.equal(base, m(unlabeled)), "restoration")
    return dict(combined=combined, scale=scale, translate=edits), gain, v


@torch.no_grad()
def consistency_gate(m, proposal, x, columns):
    """Return edits only on observed class inconsistency. No labels. This cannot certify improvement."""
    require(
        not m.training and len(x) > 0 and len(columns) > 1,
        "eval, samples and class group required",
    )
    s, k, _ = instruments(m)
    a = m(x)
    require(a.ndim == 2 and torch.isfinite(a).all(), "invalid output")
    require(
        len(columns) == len(set(columns))
        and all(type(i) is int and 0 <= i < a.size(1) for i in columns),
        "classes",
    )
    with apply_all(k, proposal):
        b = m(x)
    require(torch.isfinite(b).all() and torch.equal(m(x), a), "output or restoration")
    keep = [i for i in range(a.size(1)) if i not in columns]
    require(torch.equal(a[:, keep], b[:, keep]), "collateral change")
    mask = a[:, columns].argmax(1) != b[:, columns].argmax(1)
    return (proposal if mask.any() else []), mask


def unanimous_views(stock, proposed, peers):
    """Boolean action mask. Caller maps each other view back into the sample's class order."""
    require(
        stock.ndim == 1
        and proposed.shape == stock.shape
        and peers.ndim == 2
        and peers.size(0) == len(stock)
        and peers.size(1) > 0,
        "need peers for each row",
    )
    require(
        all(
            t.dtype == torch.long and t.device == stock.device and (t >= 0).all()
            for t in [stock, proposed, peers]
        ),
        "class indices",
    )
    return (stock != proposed) & (peers == proposed[:, None]).all(1)
