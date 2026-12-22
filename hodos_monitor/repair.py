"""Calibration-only candidate evaluation. No model loaders or reference side channels."""

from contextlib import ExitStack

import torch

from .access import Edit, Site, instruments, parameter
from .live_controls import _install


def screen_gains(model, names, forward, targets, gains=(-1.0, -0.5, 0.5)):
    """forward(n) evaluates n copies in consecutive blocks, returning [n*batch,classes].
    Intended for independent rows, single-use bias-free Linear sites, eval mode.
    """
    s, k, _ = instruments(model)
    if model.training or not names or len(set(names)) != len(names) or not len(targets):
        raise ValueError("eval mode, distinct sites and nonempty batch required")
    b = len(targets)
    arms = [(None, 1.0), (None, 1.0)] + [(n, a) for n in names for a in gains]
    seen = []

    def change(name):
        def fn(t, idx):
            if len(t) != b * len(arms) or name in seen:
                raise ValueError("batch or reuse")
            seen.append(name)
            y = t.clone()
            for j, (n, a) in enumerate(arms):
                if n == name:
                    y[b * j : b * (j + 1)] *= a
            return y

        return fn

    with torch.no_grad(), ExitStack() as st:
        for n in names:
            m = s.modules[n]
            if not isinstance(m, torch.nn.Linear) or m.bias is not None:
                raise ValueError("bias-free Linear required")
            st.callback(_install(s, Site(n), change(n)).remove)
        z = forward(len(arms)).float().reshape(len(arms), b, -1)
        if (
            set(seen) != set(names)
            or not torch.isfinite(z).all()
            or not torch.equal(z[0], z[1])
        ):
            raise ValueError("missing signal, invalid score or pass drift")
        logp = (
            z.log_softmax(-1)
            .gather(2, targets.view(1, b, 1).expand(len(arms), -1, -1))
            .squeeze(-1)
        )
        report = [
            dict(
                site=n,
                gain=a,
                hits=int((x.argmax(-1) == targets).sum()),
                logp=float(p.mean()),
                top=x.argmax(-1).tolist(),
            )
            for (n, a), x, p in zip(arms, z, logp)
        ]
        best = max(report, key=lambda r: (r["hits"], r["logp"]))
        if best["hits"] <= report[0]["hits"]:
            return None, report
        site = parameter(best["site"] + ".weight")
        return Edit(site, s.read(site) * best["gain"], "gain screen"), report
