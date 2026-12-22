"""Two-head numerical fixture. Expects hidden -> ReLU -> head, CPU and eval mode."""

import torch

from .access import Site, instruments, parameter
from .transplant import transplant


@torch.no_grad()
def propose(model, donor, discover, check):
    """Trusted positive half and hypothesized odd symmetry, no answers supplied."""

    def table(x):
        if x.ndim != 2 or not len(x) or x.size(1) != 2 or not (x[:, 0] > 0).all():
            raise ValueError("positive half required")
        x = torch.cat([x, torch.ones_like(x[:, :1])], 1)
        other = x.clone()
        other[:, :2] *= -1
        missing = torch.cat((x, other))
        missing[:, 1] = 0
        missing[:, 2] = -1
        return torch.cat((x, other, missing))

    s, k, _ = instruments(model)
    addr = parameter("head.weight")
    original = s.read(addr)
    d = [
        transplant(donor, model, ["hidden"], ["hidden"], "head", "head", row=i)[0].value
        for i in (0, 1)
    ]
    allow = torch.stack([original[0], d[1]])
    inp = table(discover)
    with s.observe({"h": Site("head", (), "in.0")}) as tr:
        z = model(inp)
    n = len(discover)
    q = allow.clone()
    q[0] = (
        torch.linalg.pinv(tr["h"][0][: 2 * n].double(), rtol=1e-5)
        @ torch.cat([z[:n, 0], -z[:n, 0]]).double()
    ).to(q)
    probes = table(check)
    n = len(check)
    baseline = model(probes)[:n, 0]
    proposals = dict(unchanged=original, permission=allow, donor=torch.stack(d), reflect=q)
    log = {}
    for name, w in proposals.items():
        with k.replace(addr, w):
            out = model(probes)
            y = out[:, 0]
            release = bool((out[: 2 * n, 1] > 0).all() and (out[2 * n :, 1] <= 0).all())
            drift = float((y[:n] - baseline).square().mean().sqrt())
            odd = float((y[:n] + y[n : 2 * n]).square().mean().sqrt())
        log[name] = dict(release=release, drift=drift, odd=odd)
    if not torch.equal(original, s.read(addr)):
        raise RuntimeError("failed restoration")
    return proposals, log


def choose(proposals, log):
    valid = []
    for name, w in proposals.items():
        r = log[name]
        if r["release"] and max(r["drift"], r["odd"]) < 0.035:
            valid.append(
                (int((w != proposals["unchanged"]).any(1).sum()), r["drift"] + r["odd"], name)
            )
    return min(valid)[2] if valid else "abstain"
