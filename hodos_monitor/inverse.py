"""Single local solve for small differentiable regression modules."""

import torch

from .access import instruments, parameter


def local_inverse(model, discovery, validation, *, tol=1e-4, max_elements=2000000):
    if model.training:
        raise ValueError("eval mode required")
    s, k, _ = instruments(model)
    x, y = discovery
    vx, vy = validation

    def hit(z, y):
        return (z - y).abs().amax(1) <= tol

    with torch.no_grad():
        z = model(x)
        v = model(vx)
        if z.ndim != 2 or z.shape != y.shape or v.shape != vy.shape:
            raise ValueError("matrix targets required")
        if not all(torch.isfinite(a).all() for a in (z, y, v, vy)):
            raise ValueError("nonfinite")
        if hit(z, y).all() or hit(v, vy).all():
            return {}, dict(reason="ceiling")
        residual = (y - z).reshape(-1).double()
        best = float(residual.norm())
        choice = None
        log = []
        for name, w in model.named_parameters():
            if w.ndim != 2 or not name.endswith(".weight"):
                continue
            if w.numel() * z.numel() > max_elements or w.numel() ** 2 > max_elements:
                raise ValueError("dense derivative exceeds limit")
            site = parameter(name)
            value = s.read(site)

            def fn(q, name=name):
                return torch.func.functional_call(model, {name: q}, (x,))

            jac = torch.func.jacfwd(fn)(value).reshape(z.numel(), *w.shape).double()
            for i in range(len(w)):
                a = jac[:, i]
                delta = torch.linalg.pinv(a, rtol=1e-6) @ residual
                cand = value.clone()
                cand[i] += delta.to(value)
                with k.replace(site, cand):
                    err = float((model(x) - y).double().norm())
                log.append(
                    (name, i, float(delta.norm()), float((a @ delta - residual).norm()), err)
                )
                if err < best:
                    choice = (name, cand)
                    best = err
        if not choice:
            return {}, dict(reason="no gain", search=log)
        n, q = choice
        with k.replace(parameter(n), q):
            new = hit(model(vx), vy)
        if not torch.equal(z, model(x)):
            raise RuntimeError("restoration")
        old = hit(v, vy)
        accept = bool(new.sum() > old.sum() and not (old & ~new).any())
        return ({n: q} if accept else {}), dict(
            reason="accepted" if accept else "validation", search=log
        )
