"""Two-sided checks of CPU Linear weights. Requires a trusted, externally pinned record.
No activation data. Recover exact historical bytes or decline the entire proposal.
"""

import hashlib

import torch
from torch import nn

from .access import Edit, instruments, parameter
from .discovery import require


def fingerprint(w):
    return hashlib.sha256(w.contiguous().view(torch.uint8).numpy().data).hexdigest()


def layers(m):
    result = {}
    seen = [
        p.untyped_storage().data_ptr() for _, p in m.named_parameters(remove_duplicate=False)
    ]
    for n, layer in m.named_modules():
        if type(layer) is not nn.Linear:
            continue
        w = layer.weight
        require(
            w.device.type == "cpu"
            and w.is_floating_point()
            and seen.count(w.untyped_storage().data_ptr()) == 1,
            "CPU untied dense layers only",
        )
        result[(n + "." if n else "") + "weight"] = w
    require(len(result) > 0, "nothing to cover")
    return result


def projections(n, w, r):
    g = torch.Generator().manual_seed(int(hashlib.sha256(n.encode()).hexdigest()[:15], 16))
    return [
        torch.randn(*shape, dtype=torch.double, generator=g)
        for shape in [(r, w.size(0)), (w.size(1), r)]
    ]


@torch.no_grad()
def record(m, rank=2):
    require(type(rank) is int and rank > 0, "rank")
    scope, _, _ = instruments(m)
    rec = {}
    for n in layers(m):
        w = scope.read(parameter(n))
        require(torch.isfinite(w).all(), "nonfinite")
        left, r = projections(n, w, rank)
        a = w.double()
        rec[n] = dict(
            size=list(w.shape),
            dtype=str(w.dtype),
            digest=fingerprint(w),
            left=left @ a,
            right=a @ r,
        )
    return rec


@torch.no_grad()
def repair(m, rec):
    require(
        isinstance(rec, dict) and layers(m).keys() == rec.keys(), "missing or extra reference"
    )
    s, _, _ = instruments(m)
    edits = []
    for n, v in rec.items():
        target = parameter(n)
        w = s.read(target)
        require(v["dtype"] == str(w.dtype) and list(w.shape) == v["size"], "schema mismatch")
        if fingerprint(w) == v["digest"]:
            continue
        require(torch.isfinite(w).all(), "nonfinite damage")
        left, r = projections(n, w, len(v["left"]))
        a = w.double()
        y = v["right"] - a @ r
        z = v["left"] - left @ a
        delta = (y @ torch.linalg.pinv(left @ y, rtol=1e-9)) @ z
        candidate = torch.where(delta.abs() < 1.0e-11, a, a + delta).to(w)
        require(fingerprint(candidate) == v["digest"], "reconstruction not exact: " + n)
        edits.append(Edit(target, candidate, "two-sided verified reconstruction"))
    return edits
