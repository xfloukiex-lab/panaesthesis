"""Algebra on declared linear, linear, ReLU, scalar paths. Verify graph separately."""

import torch

from .access import Edit, instruments, parameter


def _path(model, names):
    if model.training or len(names) != 3 or len(set(names)) != 3:
        raise ValueError("three distinct dense sites in eval mode")
    scope = instruments(model)[0]
    res = []
    for name in names:
        layer = scope.modules[name]
        if type(layer) is not torch.nn.Linear or layer.bias is not None:
            raise ValueError("bias free dense layers required")
        if layer.weight.device.type != "cpu" or not torch.isfinite(layer.weight).all():
            raise ValueError("finite CPU weights")
        res.append(scope.read(parameter(name + ".weight")).double())
    e, w, h = res
    if e.size(0) != w.size(1) or h.shape != (1, len(w)):
        raise ValueError("nonconforming path")
    return e, w, h[0]


@torch.no_grad()
def project_rays(donor, recipient, source_path, target_path):
    """Match sign-compatible rectifiers and absorb coefficient magnitudes.
    Return one Edit, (A,B) for the additive B@A, and omitted contributions.
    If unit counts disagree this is approximate. No off-subspace guarantee.
    """
    e, w, h = _path(donor, source_path)
    r, v, g = _path(recipient, target_path)
    if e.size(1) != r.size(1) or int(torch.linalg.matrix_rank(r)) != r.size(1):
        raise ValueError("incompatible inputs or rank-deficient recipient encoding")
    dst = recipient.get_parameter(target_path[1] + ".weight")
    if (
        sum(
            p.untyped_storage().data_ptr() == dst.untyped_storage().data_ptr()
            for _, p in recipient.named_parameters(remove_duplicate=False)
        )
        != 1
    ):
        raise ValueError("aliased weight")
    p = w @ e
    goal = torch.zeros(len(g), e.size(1), dtype=p.dtype)
    kept = []
    omitted = []
    for sign in [-1, 1]:
        a = (sign * h > 0).nonzero().flatten()
        b = (sign * g > 0).nonzero().flatten()
        a = a[(p[a].norm(dim=1) * h[a].abs()).argsort(descending=True)]
        b = b[g[b].abs().argsort(descending=True)]
        for src, tar in zip(a.tolist(), b.tolist()):
            goal[tar] = p[src] * (h[src] / g[tar])
            kept.append((src, tar))
        omitted.extend(a[len(b) :].tolist())
    if not kept:
        raise ValueError("no sign-compatible units")
    A = torch.linalg.pinv(r)
    B = goal - v @ r
    candidate = (v + B @ A).to(dst)
    tensors = (A.to(dst), B.to(dst))
    if not all(torch.isfinite(t).all() for t in (candidate, *tensors)):
        raise ValueError("nonfinite proposal")
    return (
        Edit(parameter(target_path[1] + ".weight"), candidate, "rectifier projection"),
        tensors,
        dict(
            kept=kept,
            dropped=omitted,
            full_rank=int(torch.linalg.matrix_rank(B @ A)),
            unit_error_bound=float((p[omitted].norm(dim=1) * h[omitted].abs()).sum()),
        ),
    )
