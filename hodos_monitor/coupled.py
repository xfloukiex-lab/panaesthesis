"""Bounded two-scalar fallback for independent validation after a single-site abstention."""

import itertools
from contextlib import ExitStack, contextmanager

import torch

from .access import Edit, instruments, parameter


@contextmanager
def apply_all(knife, edits):
    with ExitStack() as st:
        for e in edits:
            st.enter_context(knife.apply(e))
        yield


@torch.no_grad()
def two_site(model, x, y, check, expected, tolerance=1e-4, limit=24):
    if model.training or sum(v.numel() for v in model.parameters()) > 128:
        raise ValueError("small eval models only")
    if not len(check) or not len(x) or tolerance <= 0:
        raise ValueError("trusted probe sets required")
    s, k, _ = instruments(model)
    sites = [
        parameter((n + "." if n else "") + "weight", (i, j))
        for n, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear)
        for i, j in itertools.product(range(layer.out_features), range(layer.in_features))
    ]
    if len(sites) < 2:
        raise ValueError("no pairs")
    old = torch.stack([s.read(site) for site in sites])
    if old.dtype not in (torch.float32, torch.float64) or old.device.type != "cpu":
        raise ValueError("float CPU")
    base = model(x)
    if base.shape != y.shape:
        raise ValueError("shape")
    e = (y - base).flatten().double()
    if e.abs().max() <= tolerance:
        return [], []

    def changes(index, q):
        return [Edit(sites[j], v, "joint inverse") for j, v in zip(index, q)]

    def residual(index, q):
        with apply_all(k, changes(index, q)):
            return (y - model(x)).flatten().double()

    def jac(index, q):
        d = 0.001 if old.dtype == torch.float32 else 1.0e-5
        return torch.stack(
            [
                (residual(index, q - d * t) - residual(index, q + d * t)) / (2 * d)
                for t in torch.eye(len(index), dtype=old.dtype)
            ],
            1,
        )

    J = torch.cat([jac([i], old[i : i + 1]) for i in range(len(old))], 1)
    pairs = torch.combinations(torch.arange(len(old)))
    A = J.T[pairs].transpose(1, 2)
    guess = torch.linalg.pinv(A, rtol=1e-7) @ e
    err = (A @ guess.unsqueeze(-1) - e.view(1, -1, 1)).norm(dim=1).flatten()
    logs = []
    best = None
    for j in err.argsort()[:limit].tolist():
        i = pairs[j].tolist()
        v = old[i]
        r = e
        for step in range(6):
            z = guess[j] if not step else torch.linalg.pinv(jac(i, v), rtol=1e-7) @ r
            if not torch.isfinite(z).all() or z.norm() > 100:
                break
            q = v + z.to(v)
            new = residual(i, q)
            if new.norm() >= r.norm():
                break
            r, v = new, q
            if r.abs().max() <= tolerance * 0.01:
                break
        logs.append(
            dict(
                sites=[(sites[t].module, sites[t].index) for t in i],
                peak=float(r.abs().max()),
                norm=float((v - old[i]).norm()),
            )
        )
        if r.abs().max() <= tolerance:
            best = changes(i, v)
            break
    if not torch.equal(base, model(x)):
        raise RuntimeError("restoration")
    if best:
        with apply_all(k, best):
            z = model(check)
            if z.shape != expected.shape:
                raise ValueError("validation shape")
            logs[-1]["veto"] = float((z - expected).abs().max())
        if logs[-1]["veto"] <= tolerance:
            return best, logs
    return [], logs
