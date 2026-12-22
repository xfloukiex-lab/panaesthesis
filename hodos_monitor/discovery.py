"""Interventional discovery for deterministic batch-first dense paths.
Unsupported graphs fail closed. No name or registration-order assumptions.
"""

from copy import deepcopy

import torch
from torch import nn

from .access import Edit, Site, instruments, parameter
from .coupled import apply_all


class Unsupported(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise Unsupported(reason)


def columns(m, x):
    y = m(x)
    require(
        isinstance(y, torch.Tensor) and y.ndim == 2 and torch.isfinite(y).all(),
        "finite matrix output required",
    )
    return y


@torch.no_grad()
def discover(m, x, column):
    require(
        not m.training and x.ndim == 2 and len(x) > 2 * x.size(1),
        "eval and sufficient probe rows required",
    )
    s, k, g = instruments(m)
    sites = {
        n: layer
        for n, layer in m.named_modules()
        if n and type(layer) in (nn.Linear, nn.ReLU, nn.Tanh, nn.SiLU, nn.GELU)
    }
    targets = {(n, d): Site(n, (), d) for n in sites for d in ["in.0", "out"]}
    with s.observe(targets) as tape:
        y = columns(m, x)
    require(0 <= column < y.size(1), "bad requested column")
    logs = {}
    hits = []
    for n, mod in sites.items():
        if not tape[n, "out"]:
            continue
        with k.cut(Site(n)):
            delta = (columns(m, x) - y).abs().amax(0)
        require(torch.equal(columns(m, x), y), "nondeterminism or failed restoration")
        logs[n] = delta.tolist()
        if delta[column] > 1.0e-6:
            hits.append(n)
    # Walk backward from the actual selected output tensor on this probe.
    matches = [
        (n, j)
        for n in hits
        if type(sites[n]) is nn.Linear and len(tape[n, "out"]) == 1
        for j in range(tape[n, "out"][0].size(1))
        if torch.equal(tape[n, "out"][0][:, j], y[:, column])
    ]
    require(len(matches) == 1, "ambiguous or indirect output")
    name, j = matches[0]
    path = []
    idx = 0
    while True:
        require(name not in path, "recurrent path")
        path.insert(0, name)
        v = tape[name, "in.0"][idx]
        if torch.equal(x, v):
            break
        parents = [
            (n, i) for n in hits for i, z in enumerate(tape[n, "out"]) if torch.equal(z, v)
        ]
        require(len({n for n, i in parents}) == 1, "non-module or ambiguous edge")
        # Equivalent replay of the very same layer is safe only if all candidate inputs agree.
        first = tape[parents[0][0], "in.0"][parents[0][1]]
        require(
            all(torch.equal(first, tape[n, "in.0"][i]) for n, i in parents),
            "ambiguous reused module",
        )
        name, idx = parents[0]
    require(set(path) == set(hits), "additional causal dependencies")
    info = dict(path=path, cut=logs, row=j, width=y.size(1))
    return info, tape


def _collapse(m, info, stop):
    mats = []
    for n in info["path"][:stop]:
        mod = m.get_submodule(n)
        require(type(mod) is nn.Linear and mod.bias is None, "nonlinear or biased prefix")
        mats.append(mod.weight.detach().double())
    require(bool(mats), "missing encoder")
    a = mats[0]
    for b in mats[1:]:
        a = b @ a
    return a


@torch.no_grad()
def extract(d, info):
    """Compile one causal output, collapsing consecutive linear maps."""
    ops = []
    for n in info["path"]:
        layer = deepcopy(d.get_submodule(n))
        if (
            type(layer) is nn.Linear
            and ops
            and type(ops[-1]) is nn.Linear
            and layer.bias is None
            and ops[-1].bias is None
        ):
            w = layer.weight.double() @ ops.pop().weight.double()
            layer = nn.Linear(w.size(1), len(w), bias=False).to(layer.weight)
            layer.weight.copy_(w)
        ops.append(layer)
    head = ops[-1]
    j = info["row"]
    last = nn.Linear(head.in_features, 1, bias=head.bias is not None).to(head.weight)
    last.weight.copy_(head.weight[j : j + 1])
    if last.bias is not None:
        last.bias.copy_(head.bias[j : j + 1])
    ops[-1] = last
    return nn.Sequential(*ops).eval()


class Extended(nn.Module):
    def __init__(self, host, extra):
        super().__init__()
        self.host = host
        self.extra = extra

    def forward(self, x):
        return torch.cat((self.host(x), self.extra(x)), 1)


@torch.no_grad()
def propose(d, r, x, source=0, dest=0):
    """Two installation modes. Appended channel preserves the old outputs by design."""
    di, dt = discover(d, x, source)
    ri, rt = discover(r, x, dest)
    sub = extract(d, di)
    log = dict(source=di, destination=ri)
    goal = d(x)[:, source]
    base = r(x)
    require(
        torch.allclose(sub(x)[:, 0], goal, atol=2e-5, rtol=2e-5),
        "extracted computation fails replay",
    )
    p = ri["path"]
    a = di["path"]
    try:
        require(
            len(p) >= 4
            and len(a) >= 3
            and type(d.get_submodule(a[-2])) is type(r.get_submodule(p[-2]))
            and type(r.get_submodule(p[-2])) is not nn.Linear,
            "incompatible activation",
        )
        for n in p[-3:]:
            require(
                len(rt[n, "out"]) == 1
                and all(v == 0 for j, v in enumerate(ri["cut"][n]) if j != dest),
                "shared protected computation",
            )
        h = r.get_submodule(p[-1])
        mid = r.get_submodule(p[-3])
        require(
            type(mid) is nn.Linear
            and mid.bias is None
            and h.bias is None
            and h.out_features == 1,
            "recipient boundary",
        )
        require(
            type(d.get_submodule(a[-1])) is nn.Linear and d.get_submodule(a[-1]).bias is None,
            "donor boundary",
        )
        E = _collapse(r, ri, -3)
        D = _collapse(d, di, -2)
        require(
            int(torch.linalg.matrix_rank(E)) == E.size(1) and D.size(0) <= mid.out_features,
            "rank or capacity",
        )
        W = mid.weight.detach()
        V = torch.zeros_like(h.weight)
        V[0, : len(D)] = d.get_submodule(a[-1]).weight[di["row"]]
        delta = torch.zeros_like(W, dtype=torch.double)
        delta[: len(D)] = (D - W[: len(D)].double() @ E) @ torch.linalg.pinv(E)
        ptrs = [
            z.untyped_storage().data_ptr()
            for _, z in r.named_parameters(remove_duplicate=False)
        ]
        require(
            all(
                ptrs.count(z.untyped_storage().data_ptr()) == 1 for z in (mid.weight, h.weight)
            ),
            "weight alias",
        )
        edits = [
            Edit(parameter(p[-3] + ".weight"), (W.double() + delta).to(W)),
            Edit(parameter(p[-1] + ".weight"), V),
        ]
        keep = [j for j in range(base.size(1)) if j != dest]
        with apply_all(instruments(r)[1], edits):
            z = r(x)
            require(
                torch.equal(z[:, keep], base[:, keep])
                and torch.allclose(z[:, dest], goal, atol=2e-5, rtol=2e-5),
                "probe mismatch",
            )
        log["rank"] = int(torch.linalg.matrix_rank(delta))
    except Unsupported as ex:
        log["declined"] = str(ex)
        edits = []
    require(torch.equal(base, r(x)), "failed restoration")
    return edits, sub, log
