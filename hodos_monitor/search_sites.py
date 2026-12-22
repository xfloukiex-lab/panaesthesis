"""Experimental Panaesthesis site search. No model names, known patch or layer numbers.
Inputs are matched observations, not necessarily causal. Inference only.
"""

import numpy as np
import torch


def _rank(a):
    # Equal evidence must remain equal regardless of the order modules were registered.
    x = np.asarray(a, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("finite site scores required")
    _, ix, count = np.unique(x, return_inverse=True, return_counts=True)
    mid = np.cumsum(count) - (count + 1) * 0.5
    return mid[ix] / (len(x) - 1)


def _numpy(x):
    return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _rms(a):
    return np.sqrt(np.mean(a.astype(float) ** 2))


def rank_sites(scope, pairs, *, seed=0, paired_grid=False):
    """Pass (early, late) maps for each contrast, arrays of shape [step, feature].
    Site order and names must remain stable. Limit input to the requested family.
    For an identical-prefix A/B comparison, set paired_grid=True explicitly.
    """
    names = None
    scores = []
    for early, late in pairs:
        first = list(early)
        if names is None:
            names = first
        if len(names) < 2 or first != names or list(late) != names:
            raise ValueError("inconsistent tap set or order")
        a = {k: _numpy(early[k]) for k in names}
        b = {k: _numpy(late[k]) for k in names}
        if any(a[k].shape != b[k].shape or a[k].ndim != 2 for k in names):
            raise ValueError("matched time-by-feature inputs required")
        f = scope.field(a, seed)
        g = scope.field(b, seed)
        d = g["D_matrix"] - f["D_matrix"]
        if paired_grid:
            _, before, after = scope.paired_diastema(a, b)
            d = after - before
        z = g["Z_matrix"] - f["Z_matrix"]
        np.fill_diagonal(d, 0.0)
        np.fill_diagonal(z, 0.0)
        raw = np.array(
            [_rms(b[k] - a[k]) / max(1e-20, _rms(np.concatenate((a[k], b[k])))) for k in names]
        )
        scores.append(
            dict(
                D=_rank(np.linalg.norm(d, axis=1)),
                Z=_rank(np.linalg.norm(z, axis=1)),
                A=_rank(raw),
            )
        )
    if not scores:
        raise ValueError("no pairs")
    result = {}
    for method, blocks in [("field", "DZ"), ("activation", "A")]:
        values = np.mean([s[k] for s in scores for k in blocks], axis=0)
        result[method] = [
            (names[j], float(values[j])) for j in np.argsort(-values, kind="stable")
        ]
    return result


def suggest_linear(scope, weight_name, inputs, outputs, *, seed=0):
    """Return a proposed slice and an orthogonal control, neither applied.
    X and Y have shape [example, 2, steps, units]. Use with dense out-by-in linear maps.
    This copies only selected columns. Low-energy or degenerate contrasts must be rejected.
    """
    x, y = [_numpy(z).astype(float) for z in (inputs, outputs)]
    if x.ndim != 4 or y.ndim != 4 or x.shape[:3] != y.shape[:3] or x.shape[1] != 2:
        raise ValueError("expected [example,2,time,channel]")
    dx = (x[:, 1] - x[:, 0]).mean((0, 1))
    dy = (y[:, 1] - y[:, 0]).mean((0, 1))
    ms = (x * x).mean((0, 1, 2)) + 1e-12
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or min(np.linalg.norm(dx), np.linalg.norm(dy)) < 1e-10
    ):
        raise ValueError("insufficient usable contrast")
    cols = np.argsort(-abs(dx) / np.sqrt(ms), kind="stable")[: int(np.ceil(len(dx) / 32))]
    v = dx[cols] / ms[cols]
    v = v / (v @ dx[cols] + 1e-20)
    u = -0.75 * dy
    index = (slice(None), torch.from_numpy(cols))
    weight = scope.tensor(weight_name, index)
    if weight.shape[0] != len(dy) or not weight.is_floating_point():
        raise ValueError("require floating point linear layer")
    limit = 0.05 * np.linalg.norm(_numpy(weight))
    u *= min(1.0, limit / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-20))
    if np.linalg.norm(u) < 1e-12:
        raise ValueError("no usable update")
    rng = np.random.default_rng(seed)
    axis = u / np.linalg.norm(u)
    g = rng.standard_normal(len(u))
    g -= axis * (axis @ g)
    if np.linalg.norm(g) < 1e-12:
        raise ValueError("control degenerate")
    ctrl = g / np.linalg.norm(g) * np.linalg.norm(u)

    def edit(direction):
        value = (weight.float() + torch.from_numpy(np.outer(direction, v)).float()).to(
            weight.dtype
        )
        if not torch.isfinite(value).all() or torch.equal(value, weight):
            raise ValueError("invalid or rounded-away proposal")
        return value

    return dict(index=index, original=weight, candidate=edit(u), control=edit(ctrl), u=u, v=v)
