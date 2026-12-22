"""Independent routes between two-dimensional homogeneous ReLU maps.
The caller verifies the dense chain and a single ReLU between successive maps.
"""

import itertools

import numpy as np
import torch

from .access import Edit, instruments, parameter


def matrices(model, names=("first", "middle", "head")):
    if model.training or not names:
        raise ValueError("eval mode and map names required")
    s, _, _ = instruments(model)
    w = []
    for n in names:
        m = s.modules[n]
        if not isinstance(m, torch.nn.Linear) or m.bias is not None:
            raise ValueError("bias-free dense maps only")
        a = s.read(parameter(n + ".weight")).double().cpu().numpy()
        if not np.isfinite(a).all() or a.shape[1] != (w[-1].shape[0] if w else 2):
            raise ValueError("incompatible map")
        w.append(a)
    if w[-1].shape[0] != 2:
        raise ValueError("two outputs required")
    return w


def outline(t):
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], float)
    i = np.minimum(np.floor(t).astype(int), 3)
    return corners[i] + (t - i)[:, None] * (corners[i + 1] - corners[i])


def run(x, mats, features=False):
    for a in mats[:-1]:
        x = (x @ a.T).clip(0)
    return x if features else x @ mats[-1].T


def path(x, route):
    for w in route:
        x = run(x, w)
    return x


def knots(route, cap=200000):
    """All hidden sign changes along the unit square, within floating point precision."""
    t = np.arange(5, dtype=float)
    v = outline(t)
    for mats in route:
        for j, a in enumerate(mats):
            v = v @ a.T
            if j + 1 == len(mats):
                break
            left, right = v[:-1], v[1:]
            r, c = np.nonzero(((left < 0) & (right > 0)) | ((left > 0) & (right < 0)))
            if len(t) + len(r) > cap:
                raise ValueError("piece count limit")
            if len(r):
                f = left[r, c] / (left[r, c] - right[r, c])
                nt = np.unique(np.r_[t, t[r] + f * (t[r + 1] - t[r])])
                i = (np.searchsorted(t, nt, side="right") - 1).clip(0, len(t) - 2)
                ratio = ((nt - t[i]) / (t[i + 1] - t[i]))[:, None]
                v = v[i] * (1 - ratio) + v[i + 1] * ratio
                t = nt
            v = v.clip(0)
    return t


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def locate(maps, batch=64):
    x = outline(np.arange(batch) * 4.0 / batch)
    scores = {}
    for (a, b), w in maps.items():
        via = sorted(c for i, c in maps if i == a and c not in (a, b) and (c, b) in maps)
        if len(via) != 3:
            raise ValueError("need three two-edge alternatives")
        y = run(x, w)
        z = [path(x, [maps[a, c], maps[c, b]]) for c in via]
        distances = [relative(y, yj) for yj in z]
        gap, i, j = min(
            (relative(z[i], z[j]), i, j) for i, j in itertools.combinations(range(3), 2)
        )
        score = float(np.median(distances))
        scores[a, b] = dict(
            errors=distances,
            median=score,
            pair_gap=gap,
            pair=[via[i], via[j]],
            witness=via[3 - i - j],
            flag=score > 0.1 and gap <= 0.06,
        )
    return scores


def estimate(w, routes, sparse=False):
    if sparse:
        x = outline(np.arange(16) / 4.0)
        fac = 1.0
    else:
        cuts = np.unique(np.concatenate([knots([w])] + [knots(r) for r in routes]))
        mid = (cuts[1:] + cuts[:-1]) * 0.5
        span = np.diff(cuts)
        x = outline((mid[:, None] + span[:, None] * np.array([-1, 1]) / np.sqrt(12)).ravel())
        fac = np.sqrt(np.repeat(span / 8, 2))[:, None]
    y = sum(path(x, r) for r in routes) / len(routes)
    h = run(x, w, True)
    return np.linalg.lstsq(h * fac, y * fac, rcond=1e-5)[0].T


def propose(maps, edge, score, head="head"):
    if not score["flag"]:
        return None
    a, b = edge
    w = maps[edge]

    def route(c):
        return [maps[a, c], maps[c, b]]

    pair = [route(i) for i in score["pair"]]
    third = route(score["witness"])
    q = estimate(w, pair).astype("float32").astype(float)
    v = outline(np.unique(np.r_[knots([w]), knots(third)]))
    x = outline(np.arange(256) * 4.0 / 256)
    changed = w[:-1] + [q]
    worst = float(abs(run(v, changed) - path(v, third)).max())
    before = relative(run(x, w), path(x, third))
    after = relative(run(x, changed), path(x, third))
    edit = Edit(
        parameter(head + ".weight"),
        torch.tensor(q, dtype=torch.float32),
        "cross-path regression",
    )
    return dict(
        edit=edit,
        before=before,
        after=after,
        worst=worst,
        vertices=len(v),
        allowed=after <= 0.06 and after < before * 0.5 and worst <= 0.20,
    )
