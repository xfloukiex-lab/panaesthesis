"""Small-model inverse repair on trusted checks. Does not require a task name or gradient graph."""

from dataclasses import dataclass

import torch

from .access import Edit, instruments, parameter


@dataclass
class Decision:
    edit: object
    status: str
    evidence: list


def _residual(m, x, y):
    z = m(x)
    if z.shape != y.shape or not torch.isfinite(z).all():
        raise ValueError("shape or nonfinite")
    return (y - z).flatten().double()


@torch.no_grad()
def diagnose(model, x, y, check, expected, tolerance=1e-4, max_weights=512):
    """Real-valued, deterministic CPU outputs. One small dense scalar or row.
    No inference using answer keys after selection. The veto probes never size an edit.
    """
    if (
        model.training
        or not len(x)
        or not len(check)
        or tolerance <= 0
        or not all(
            t.device.type == "cpu" and t.is_floating_point() and torch.isfinite(t).all()
            for t in (x, y, check, expected)
        )
    ):
        raise ValueError("finite CPU measurements in eval mode required")
    if any(
        p.device.type != "cpu" or p.dtype not in [torch.float32, torch.float64]
        for p in model.parameters()
    ):
        raise TypeError("use floating point CPU weights")
    if sum(p.numel() for p in model.parameters()) > max_weights:
        raise ValueError("bounded solver size exceeded")
    s, k, _ = instruments(model)
    records = []
    base = _residual(model, x, y)
    if not torch.equal(base, _residual(model, x, y)):
        raise ValueError("nondeterministic response")
    if base.abs().max() <= tolerance:
        status = (
            "unchanged"
            if _residual(model, check, expected).abs().max() <= tolerance
            else "abstain"
        )
        return Decision(None, status, records)

    def response(site, w):
        with k.replace(site, w):
            return _residual(model, x, y)

    def tangent(site, w):
        cols = []
        for e in torch.eye(w.numel(), dtype=w.dtype):
            v = e.reshape_as(w) * (1e-5 if w.dtype == torch.float64 else 0.001)
            cols.append((response(site, w - v) - response(site, w + v)) / (2 * v.norm()))
        return torch.stack(cols, 1)

    plans = []
    for n, layer in model.named_modules():
        if not isinstance(layer, torch.nn.Linear):
            continue
        name = (n + "." if n else "") + "weight"
        for i in range(layer.out_features):
            row = parameter(name, (i,))
            old = s.read(row)
            J = tangent(row, old)
            for j in list(range(len(old))) + [None]:
                site = row if j is None else parameter(name, (i, j))
                mat = J if j is None else J[:, [j]]
                w = s.read(site)
                delta = torch.linalg.pinv(mat, rtol=1e-7) @ base
                fit = (base - mat @ delta).norm() / base.norm()
                plans.append((float(fit), w.numel(), site, w, delta))
    valid = []
    for fit, size, site, w, delta in sorted(plans, key=lambda p: p[:2]):
        r = base
        v = w
        # Intersect the local linear response with the measured residual. If a ReLU
        # changes state repeat the intersection in its new region, up to five times.
        for step in range(5):
            if step:
                jac = tangent(site, v)
                delta = torch.linalg.pinv(jac, rtol=1e-7) @ r
            if not torch.isfinite(delta).all() or delta.norm() > 100:
                break
            candidate = v + delta.to(w).reshape_as(w)
            rr = response(site, candidate)
            if rr.norm() >= r.norm():
                break
            v, r = candidate, rr
            if r.abs().max() <= tolerance * 0.01:
                break
        rec = dict(
            module=site.module,
            index=list(site.index),
            linear_residual=fit,
            peak=float(r.abs().max()),
            norm=float((v - w).norm()),
            intersections=step + 1,
        )
        records.append(rec)
        if rec["peak"] <= tolerance:
            valid.append((size, rec["norm"], rec, Edit(site, v.clone(), "inverse response")))
    if not torch.equal(base, _residual(model, x, y)):
        raise RuntimeError("restoration drift")
    if valid:
        _, _, record, edit = min(valid, key=lambda a: a[:2])
        with k.apply(edit):
            record["validation"] = float(_residual(model, check, expected).abs().max())
        if record["validation"] <= tolerance:
            return Decision(edit, "proposed", records)
    return Decision(None, "abstain", records)


def predict_affected(model, edit, x, tolerance=1e-4):
    """Counterfactual region membership from input alone, no reference labels."""
    if edit is None:
        return torch.zeros(len(x), dtype=torch.bool)
    _, knife, _ = instruments(model)
    with torch.no_grad():
        before = model(x)
        with knife.apply(edit):
            after = model(x)
        if not torch.equal(before, model(x)):
            raise RuntimeError("restoration drift")
        return (after - before).abs().reshape(len(x), -1).amax(1) > tolerance
