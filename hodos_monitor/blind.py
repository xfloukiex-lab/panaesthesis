"""Finite, reversible search over dense weights. No access to clean weights."""

import itertools
from contextlib import ExitStack

import torch

from .access import Site, instruments, parameter


def variants(w):
    for i in range(len(w)):
        for a in (-1.0, 0.25, 4.0, 0.0):
            q = w.clone()
            q[i] *= a
            yield ("scale", i, a), q
    for i, j in itertools.combinations(range(len(w)), 2):
        q = w.clone()
        q[[i, j]] = w[[j, i]]
        yield ("swap", i, j), q
        for t in (-1, 1):
            q = w.clone()
            q[i] = (w[i] - t * w[j]) * 2**-0.5
            q[j] = (t * w[i] + w[j]) * 2**-0.5
            yield ("rotate", i, j, t), q


@torch.no_grad()
def select(model, discovery, validation, *, readout=False):
    """Only for small independent dense layers and pure eval-mode forwards."""
    if model.training:
        raise ValueError("eval mode required")
    s, k, _ = instruments(model)
    matrices = [n for n, v in model.named_parameters() if v.ndim == 2 and n.endswith(".weight")]
    if not matrices:
        raise ValueError("no dense weight")

    def rate(pair):
        x, y = pair
        z = model(x)
        if not torch.isfinite(z).all():
            raise ValueError("nonfinite output")
        if y.ndim == 2:
            ok = (z - y).abs().amax(1) <= 1e-4
            loss = (z - y).square().mean()
            key = (float(loss), int((~ok).sum()))
        else:
            ok = z.argmax(1) == y
            key = (int((~ok).sum()), float(torch.nn.functional.cross_entropy(z, y)))
        return key, ok

    pristine = {n: s.read(parameter(n)) for n in matrices}
    base, ok = rate(discovery)
    before, protected = rate(validation)
    log = []
    edits = {}
    if ok.all() or protected.all():
        return {}, dict(reason="ceiling", base=base, before=before)
    with ExitStack() as scope:
        for _ in range(1 if readout else 2):
            best = rate(discovery)[0]
            chosen = None
            for name in matrices:
                w = s.read(parameter(name))
                if readout:
                    if name != matrices[-1] or discovery[1].ndim != 2:
                        continue
                    with s.observe({"x": Site(name[:-7], (), "in.0")}) as v:
                        model(discovery[0])
                    q = (torch.linalg.pinv(v["x"][0].double()) @ discovery[1].double()).T.to(w)
                    tests = [(("pinv",), q)]
                else:
                    tests = variants(w)
                for op, q in tests:
                    with k.replace(parameter(name), q):
                        score, _ok = rate(discovery)
                    log.append((name, op, score))
                    if score < best:
                        best = score
                        chosen = (name, q)
            if chosen is None:
                break
            n, q = chosen
            scope.enter_context(k.replace(parameter(n), q))
            edits[n] = q
            if rate(discovery)[1].all():
                break
        after, new = rate(validation)
        accept = bool(new.sum() > protected.sum() and not (protected & ~new).any())
    if any(not torch.equal(w, s.read(parameter(n))) for n, w in pristine.items()):
        raise RuntimeError("rollback")
    return edits if accept else {}, dict(
        reason="accepted" if accept else "validation",
        base=base,
        before=before,
        after=after,
        search=log,
    )
