"""Analytical rank-one Linear updates from a measured key and desired output displacement."""

from dataclasses import dataclass

import torch

from .access import Edit, parameter


@dataclass(frozen=True)
class RankOne:
    module: str
    A: torch.Tensor
    B: torch.Tensor
    retained: float

    def edit(self, scope, scale=1.0):
        site = parameter(self.module + ".weight")
        w = scope.read(site)
        if w.shape != (self.B.shape[0], self.A.shape[1]):
            raise ValueError("shape")
        v = (w.float() + scale * (self.B @ self.A)).to(w)
        if not torch.isfinite(v).all():
            raise ValueError("nonfinite update")
        return Edit(site, v, "measured rank-one correction")


def interpolate(scope, site, key, change, protect=None, min_fraction=0.1):
    """Minimum Frobenius norm map taking key to change and annihilating protected row keys.
    The equality is in real arithmetic. Check actual precision and behavior after casting.
    """
    layer = scope.modules[site.module]
    if site.signal != "param.weight" or site.index or not isinstance(layer, torch.nn.Linear):
        raise TypeError("full Linear.weight required")
    x = key.detach().double().cpu()
    y = change.detach().double().cpu()
    if (
        x.shape != (layer.in_features,)
        or y.shape != (layer.out_features,)
        or not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
        or not x.norm()
    ):
        raise ValueError("invalid key or displacement")
    v = x
    if protect is not None:
        q = protect.detach().double().cpu()
        if q.ndim != 2 or q.size(1) != x.numel() or not torch.isfinite(q).all():
            raise ValueError("invalid reference keys")
        v = x - torch.linalg.pinv(q) @ (q @ x)
    fraction = float(v.norm() / x.norm())
    if not 0 < min_fraction <= 1 or fraction < min_fraction or (x @ v) <= 0:
        raise ValueError("key incompatible with protected directions")
    return RankOne(site.module, (v / (v @ x))[None, :].float(), y[:, None].float(), fraction)
