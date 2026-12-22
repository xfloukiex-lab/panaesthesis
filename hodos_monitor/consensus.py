"""Trust-conditional projection. Caller must establish matching task semantics."""

import math

from .transplant import kernel, maps, transplant


def reconcile(donor, receiver, dchain, rchain, dh, rh, limit=0.06):
    if limit <= 0 or not math.isfinite(limit):
        raise ValueError("limit")
    d, h = maps(donor, dchain, dh)
    r, w = maps(receiver, rchain, rh)
    loss = (
        h[0] @ kernel(d, d) @ h[0] + w[0] @ kernel(r, r) @ w[0] - 2 * w[0] @ kernel(r, d) @ h[0]
    )
    old = math.sqrt(max(float(loss), 0.0))
    e, ab, info = transplant(donor, receiver, dchain, rchain, dh, rh)
    info["before"] = old
    if old < limit or info["predicted_rmse"] >= min(limit, 0.5 * old):
        return None, None, info
    return e, ab, info


def corroborate(donor, witness, receiver, chain, head, limit=0.06):
    """Same layout only. Agreement is necessary for this rule, never proof of intent."""
    x, a = maps(donor, chain, head)
    y, b = maps(witness, chain, head)
    delta = (
        a[0] @ kernel(x, x) @ a[0] + b[0] @ kernel(y, y) @ b[0] - 2 * a[0] @ kernel(x, y) @ b[0]
    )
    gap = math.sqrt(max(0.0, float(delta)))
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("limit")
    if gap >= limit:
        return None, None, dict(witness_gap=gap)
    e, ab, report = reconcile(donor, receiver, chain, chain, head, head, limit)
    return e, ab, dict(report, witness_gap=gap)
