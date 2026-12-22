"""Estimate a projection update on measured, paired contexts. No automatic write."""

import numpy as np
import torch


def contrast(scope, weight_name, residual, inputs, writes, columns=64):
    """Arrays have axes [pair, productive/loop, time, feature]. Windows may differ across arrays.
    Supply only the final windows desired. Weight must be a dense out-by-in matrix.
    """

    def diff(x):
        if torch.is_tensor(x):
            x = x.detach().float().cpu().numpy()
        a = np.asarray(x, dtype=np.float32)
        if a.ndim != 4 or a.shape[1] != 2 or min(a.shape) == 0 or not np.isfinite(a).all():
            raise ValueError("expected finite aligned pairs")
        b = a.mean(2)
        return b[:, 1] - b[:, 0]

    dh, dx, dy = map(diff, (residual, inputs, writes))
    if len(dh) != len(dx) or dh.shape != dy.shape:
        raise ValueError("different pairs")
    w = scope.tensor(weight_name)
    if w.ndim != 2 or w.shape != (dh.shape[1], dx.shape[1]) or not 0 < columns <= w.shape[1]:
        raise ValueError("wrong orientation or budget")
    u = dh.mean(0)
    norm = np.linalg.norm(u[None, :], axis=1)[0]
    if not np.isfinite(norm) or norm <= 1e-8:
        raise ValueError("no stable contrast")
    u = u / norm
    p = u @ w.float().cpu().numpy()
    scores = p * dx.mean(0)
    cols = np.argsort(-scores, kind="stable")[:columns].copy()
    return dict(
        name=weight_name,
        score=float(dy.mean(0) @ u),
        pair_scores=dy @ u,
        indices=torch.from_numpy(cols),
        direction=torch.from_numpy(u),
        projection=torch.from_numpy(p[cols]),
        positive=int((scores[cols] > 0).sum()),
    )


def proposal(scope, record, strength):
    """Return the selected weight slice for a temporary Hodotome.weight test."""
    if not np.isfinite(strength):
        raise ValueError("invalid strength")
    idx = (slice(None), record["indices"])
    w = scope.tensor(record["name"], idx)
    delta = torch.outer(record["direction"], record["projection"])
    if delta.shape != w.shape:
        raise ValueError("slice mismatch")
    return idx, (w.float() - float(strength) * delta.to(w.device)).to(w.dtype)
