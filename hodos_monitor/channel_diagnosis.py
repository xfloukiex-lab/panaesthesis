"""Fit a positive channel gain on an alternating dense ReLU chain.
The physical origin of a functional discrepancy may be ambiguous.
"""

import math

import torch
from torch import nn

from .access import Edit, Site, instruments, parameter
from .coupled import apply_all


def boundaries(m):
    if type(m) is not nn.Sequential or m.training or len(m) < 3 or len(m) % 2 != 1:
        raise ValueError("eval dense ReLU chain expected")
    names = list(m._modules)
    if len(set(map(id, m))) != len(m):
        raise ValueError("reused module")
    for i, layer in enumerate(m):
        if type(layer) is not (nn.ReLU if i % 2 else nn.Linear) or (i % 2 and layer.inplace):
            raise ValueError("only plain dense and out-of-place ReLU")
    ptrs = [
        p.untyped_storage().data_ptr() for _, p in m.named_parameters(remove_duplicate=False)
    ]
    if len(set(ptrs)) != len(ptrs) or any(p.device.type != "cpu" for p in m.parameters()):
        raise ValueError("shared storage or non-CPU chain")
    return {names[i]: (names[i - 1], names[i + 1], i) for i in range(1, len(m), 2)}


@torch.no_grad()
def capture(m, x):
    if x.ndim != 2 or not len(x) or not torch.isfinite(x).all():
        raise ValueError("finite nonempty matrix")
    s = instruments(m)[0]
    with s.observe({k: Site(k) for k in boundaries(m)}) as rec:
        z = m(x)
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite result")
    return z, {k: v[0] for k, v in rec.items()}


def witness(hidden):
    return {n: h.mean(0) for n, h in hidden.items()}


@torch.no_grad()
def rescale(m, node, unit, gain, side):
    before, after, i = boundaries(m)[node]
    if not 0 <= unit < m[i - 1].out_features or not 0 < gain < float("inf"):
        raise ValueError("channel or positive gain")
    if side == "incoming":
        sites = [parameter(before + ".weight", (unit,))]
        if m[i - 1].bias is not None:
            sites.append(parameter(before + ".bias", (unit,)))
    elif side == "outgoing":
        sites = [parameter(after + ".weight", (slice(None), unit))]
    else:
        raise ValueError("side")
    s = instruments(m)[0]
    return [Edit(a, s.read(a) * gain, "equivalent gain " + side) for a in sites]


def _loss(z, y):
    return (
        float((z - y).square().mean())
        if y.ndim == 2
        else float(nn.functional.cross_entropy(z, y))
    )


@torch.no_grad()
def search(m, x, y, limit=6):
    """Screen all hidden channels, refine top directions. Verify on a separate partition."""
    z, h = capture(m, x)
    if (
        not len(y)
        or not torch.isfinite(y).all()
        or not (y.shape == z.shape or y.shape == z.shape[:1])
    ):
        raise ValueError("reference logits or class indices")
    if not 1 <= limit <= 64:
        raise ValueError("refinement limit")
    ref = y.ndim == 2
    if ref and torch.equal(z, y):
        return None, []
    trials = []
    links = boundaries(m)
    for node, v in h.items():
        tail = m[links[node][2] + 1 :]
        for unit in range(v.size(1)):
            if not v[:, unit].any():
                continue
            a = v.clone()

            def f(g, a=a, unit=unit, v=v, tail=tail):
                a[:, unit] = g * v[:, unit]
                return tail(a)

            if ref:
                j = z - f(0.0)
                beta = float(((y - z) * j).sum() / j.square().sum().clamp_min(1e-24))
                g = min(20.0, max(0.05, 1 + beta))
                loss = _loss(f(g), y)
            else:
                loss, g = min((_loss(f(g), y), g) for g in [0.1, 0.5, 1.0, 1.5, 3.0])
            trials.append((loss, node, unit, g))
    if not trials:
        return None, []
    best = []
    for approx, node, unit, g0 in sorted(trials)[:limit]:
        v = h[node]
        a = v.clone()
        tail = m[links[node][2] + 1 :]

        def val(loggain, a=a, unit=unit, v=v, tail=tail):
            a[:, unit] = v[:, unit] * math.exp(loggain)
            return _loss(tail(a), y)

        lo, hi = math.log(0.05), math.log(20.0)
        for _ in range(58):
            left = (2 * lo + hi) / 3
            r = (lo + 2 * hi) / 3
            if val(left) < val(r):
                hi = r
            else:
                lo = left
        g = math.exp((lo + hi) / 2)
        best.append(min((approx, node, unit, g0), (val(math.log(g)), node, unit, g)))
    loss, node, u, g = min(best)
    if loss >= _loss(z, y):
        return None, sorted(trials)
    return dict(node=node, unit=u, gain=g, loss=loss), sorted(trials)


@torch.no_grad()
def resolve(m, x, choice, means=None):
    """Return ambiguity explicitly. Default outgoing is just a functional candidate."""
    info = dict(verdict="ambiguous", side="outgoing")
    if means is None:
        return info
    if set(means) != set(boundaries(m)):
        raise ValueError("witness keys")
    k = instruments(m)[1]
    scores = {}
    for side in ("incoming", "outgoing"):
        edits = rescale(m, choice["node"], choice["unit"], choice["gain"], side)
        with apply_all(k, edits):
            now = witness(capture(m, x)[1])
        for name, v in now.items():
            if means[name].shape != v.shape or not torch.isfinite(means[name]).all():
                raise ValueError("invalid witness")
        scores[side] = max(float((v - means[n]).abs().max()) for n, v in now.items())
    info["errors"] = scores
    if min(scores.values()) <= 1e-5 and max(scores.values()) > 1e-5:
        info.update(verdict="supported by witness", side=min(scores, key=scores.get))
    elif min(scores.values()) > 1e-5:
        info["verdict"] = "inconsistent"
    return info
