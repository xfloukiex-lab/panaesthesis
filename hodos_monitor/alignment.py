"""Label-free feature alignment on a declared compatible dense boundary."""

from dataclasses import dataclass

import torch

from .access import Edit, instruments, parameter


@dataclass(frozen=True)
class AffineMap:
    matrix: torch.Tensor
    offset: torch.Tensor


def _dense(x):
    if (
        not isinstance(x, torch.Tensor)
        or x.device.type != "cpu"
        or not x.is_floating_point()
        or not torch.isfinite(x).all()
    ):
        raise ValueError("finite floating CPU features required")
    return x.detach().double()


@torch.no_grad()
def ridge_map(x, z, ridge=0.01):
    """Rows of x map into z. Relative ridge as fraction of mean Gram diagonal."""
    x, z = _dense(x), _dense(z)
    if not (
        x.ndim == z.ndim == 2
        and x.size(0) == z.size(0) >= 2
        and x.size(1) > 0
        and z.size(1) > 0
        and 0 < ridge < float("inf")
    ):
        raise ValueError("paired 2d observations and positive ridge required")
    u, v = x.mean(0), z.mean(0)
    g = (x - u).T @ (x - u)
    if g.trace() <= 0:
        raise ValueError("no feature variation")
    t = torch.linalg.solve(
        g + ridge * g.diag().mean() * torch.eye(len(u), dtype=g.dtype), (x - u).T @ (z - v)
    )
    return AffineMap(t, v - u @ t)


@torch.no_grad()
def observe_once(model, site, call):
    if model.training or site.signal.startswith("param."):
        raise ValueError("eval signal required")
    s = instruments(model)[0]
    with s.observe({"v": site}) as log:
        call()
    if len(log["v"]) != 1:
        raise ValueError("expected exactly one activation")
    return log["v"][0]


@torch.no_grad()
def dense_graft(source, destination, source_layers, destination_layers, alignment):
    """Propose affine weights and biases. Caller verifies graph and activation compatibility."""
    if (
        source.training
        or destination.training
        or not source_layers
        or len(source_layers) != len(destination_layers)
    ):
        raise ValueError("paired eval dense paths required")
    s, d = instruments(source)[0], instruments(destination)[0]
    t = _dense(alignment.matrix)
    c = _dense(alignment.offset)
    if t.ndim != 2 or c.shape != (t.size(1),):
        raise ValueError("invalid affine map")
    ptrs = [
        p.untyped_storage().data_ptr()
        for _, p in destination.named_parameters(remove_duplicate=False)
    ]
    if len(set(destination_layers)) != len(destination_layers):
        raise ValueError("repeated destination")
    edits = []
    for i, (a, b) in enumerate(zip(source_layers, destination_layers)):
        for m in (s.modules[a], d.modules[b]):
            if type(m) is not torch.nn.Linear or m.bias is None:
                raise ValueError("ordinary biased dense layer required")
        w = _dense(s.read(parameter(a + ".weight")))
        bias = _dense(s.read(parameter(a + ".bias")))
        if i == 0:
            if w.size(1) != t.size(1):
                raise ValueError("map width")
            bias = bias + w @ c
            w = w @ t.T
        for suffix, value in [(".weight", w), (".bias", bias)]:
            dst = destination.get_parameter(b + suffix)
            if (
                dst.device.type != "cpu"
                or dst.shape != value.shape
                or ptrs.count(dst.untyped_storage().data_ptr()) != 1
            ):
                raise ValueError("incompatible target or shared storage")
            v = value.to(dst)
            if not torch.isfinite(v).all():
                raise ValueError("invalid result")
            edits.append(Edit(parameter(b + suffix), v, "aligned dense graft"))
    return edits
