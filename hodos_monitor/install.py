"""Bounded repair with independent release checks. All writes go to a new file."""

import copy
import io
import os
import tempfile
from pathlib import Path

import torch

from .access import Edit, instruments
from .autorepair import diagnose
from .coupled import apply_all, two_site


@torch.no_grad()
def propose(model, measurements, tol=1e-4):
    first = diagnose(model, **measurements, tolerance=tol)
    log = {"first": first.status, "single_evidence": first.evidence}
    if first.edit:
        return [first.edit], log
    if first.status == "abstain":
        edits, evidence = two_site(model, **measurements, tolerance=tol)
        log["joint_evidence"] = evidence
        return edits, log
    return [], log


@torch.no_grad()
def certify(model, edits, measurements, holdout, path, tol=1e-4):
    """Independent holdout provided only after proposal. Never overwrite existing paths.
    Caller supplies distinct test groups, including unrelated tasks where applicable.
    Model must be deterministic, stateless and safe to deepcopy for evaluation.
    """
    if model.training or not 0 < tol < float("inf"):
        raise ValueError("eval/tolerance")
    if not edits:
        return {"status": "no change"}
    x, y = holdout
    if (
        x.ndim < 2
        or not len(x)
        or not len(y)
        or not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
    ):
        raise ValueError("invalid holdout")
    if Path(path).exists():
        raise FileExistsError(str(path))

    def keys(a):
        return {tuple(v) for v in a.reshape(len(a), -1).tolist()}

    if keys(x) & (keys(measurements["x"]) | keys(measurements["check"])):
        raise ValueError("overlapping holdout")
    s, k, _ = instruments(model)
    before = model(x)
    initial = copy.deepcopy(model.state_dict())

    def hits(z):
        if z.shape != y.shape or not torch.isfinite(z).all():
            raise ValueError("incompatible output")
        return (z - y).abs() <= tol

    def good(z):
        return hits(z).view(len(x), -1).all(1)

    sham = [Edit(e.site, 2 * s.read(e.site) - e.value, "opposite displacement") for e in edits]
    with apply_all(k, sham):
        control = model(x)
    with apply_all(k, edits):
        fixed = model(x)
        candidate = io.BytesIO()
        torch.save(model.state_dict(), candidate)
    if not torch.equal(model(x), before) or any(
        not torch.equal(initial[n], v) for n, v in model.state_dict().items()
    ):
        raise RuntimeError("rollback")
    a, b, c = good(before), good(fixed), good(control)
    lost = int((hits(before) & ~hits(fixed)).sum())
    result = dict(
        status="rejected",
        baseline=int(a.sum()),
        correct=int(b.sum()),
        opposite=int(c.sum()),
        total=len(x),
        lost_components=lost,
        rollback=True,
    )
    if lost or not b.all() or b.sum() <= max(a.sum(), c.sum()):
        return result
    candidate.seek(0)
    other = copy.deepcopy(model)
    other.load_state_dict(torch.load(candidate, weights_only=True))
    if not torch.equal(other(x), fixed):
        raise RuntimeError("reload mismatch")
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(candidate.getvalue())
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)
    result.update(status="installed", reload=True)
    return result
