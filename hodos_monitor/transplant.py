"""Analytic transplantation for aligned bias-free affine/ReLU/linear networks."""

import math

import torch

from .access import Edit, instruments, parameter


def kernel(a, b):
    # E[relu(a x) relu(b x)^T] for x with independent standard Gaussian entries
    a = a.double()
    b = b.double()
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("input coordinates")
    scale = a.norm(dim=1)[:, None] * b.norm(dim=1)[None, :]
    c = ((a @ b.T) / scale.clamp_min(1e-300)).clamp(-1, 1)
    return scale * ((1 - c * c).clamp_min(0).sqrt() + (math.pi - c.acos()) * c) / (2 * math.pi)


def maps(model, chain, head):
    s, _, _ = instruments(model)
    if model.training or not chain:
        raise ValueError("eval and explicit dense chain required")

    def matrix(n):
        layer = s.modules[n]
        if not isinstance(layer, torch.nn.Linear) or layer.bias is not None:
            raise ValueError("bias-free Linear required")
        w = s.read(parameter(n + ".weight")).double()
        if not torch.isfinite(w).all():
            raise ValueError("nonfinite map")
        return w

    u = matrix(chain[0])
    for n in chain[1:]:
        u = matrix(n) @ u
    return u, matrix(head)


@torch.no_grad()
def transplant(
    donor, recipient, donor_chain, recipient_chain, donor_head, recipient_head, row=0, rtol=1e-9
):
    """Caller verifies one ReLU between each declared dense chain and its head.
    Return a proposed row, optional additive factors and an approximation diagnostic.
    """
    d, h = maps(donor, donor_chain, donor_head)
    r, w = maps(recipient, recipient_chain, recipient_head)
    if not 0 <= row < min(len(h), len(w)) or not 0 < rtol < 1:
        raise ValueError("row or cutoff")
    g = kernel(r, r)
    c = kernel(r, d) @ h[row]
    q = torch.linalg.pinv(g, rtol=rtol, hermitian=True) @ c
    err = h[row] @ kernel(d, d) @ h[row] - 2 * q @ c + q @ g @ q
    site = parameter(recipient_head + ".weight", (row,))
    q = q.to(recipient.get_parameter(recipient_head + ".weight"))
    if not torch.isfinite(q).all():
        raise ValueError("unstable solution")
    a = (q - w[row].to(q))[None, :]
    b = q.new_zeros((len(w), 1))
    b[row] = 1
    return (
        Edit(site, q, "Gaussian ReLU projection"),
        (a, b),
        dict(
            predicted_rmse=math.sqrt(max(0.0, float(err))),
            rank=int(torch.linalg.matrix_rank(g, rtol=rtol)),
        ),
    )
