"""Calculate a one-row readout attachment from paired native boundary states."""

from contextlib import contextmanager

import torch


def direction(early, late, finish):
    """Candidate separating a mature computation from early output, plus native boundary."""
    a = early.double().mean(0)
    b = late.double().mean(0)
    f = finish.double().mean(0)

    def project(x):
        y = x - a * (a @ x) / (a @ a)
        return y / y.norm()

    v = project(b) + project(f)
    if not torch.isfinite(v).all() or not v.norm() > 0:
        raise ValueError("no usable contrast")
    return (v / v.norm()).float()


@contextmanager
def readout(scope, name, index, delta):
    """Static additive row, leaving any tied input embedding intact."""
    layer = scope.modules[name]
    if (
        not isinstance(layer, torch.nn.Linear)
        or delta.shape != (layer.in_features,)
        or not 0 <= index < layer.out_features
        or not torch.isfinite(delta).all()
    ):
        raise ValueError("invalid target")
    v = delta.detach().clone().to(layer.weight.device, torch.float32)

    def edit(mod, args, y):
        z = y.clone()
        z[..., index] = (y[..., index].float() + (args[0].float() * v).sum(-1)).to(y)
        return z

    h = layer.register_forward_hook(edit)
    try:
        yield
    finally:
        h.remove()
