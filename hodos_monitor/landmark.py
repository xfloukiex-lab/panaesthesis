"""Recover a single changed orthogonal coordinate frame on the 5-view fixture."""

from contextlib import ExitStack, contextmanager

import numpy as np
import torch

from .access import instruments, parameter
from .detour import relative, run


def align(maps, views, proper=False):
    if len(views) != 5 or any(
        not np.isfinite(v).all()
        or v.ndim != 2
        or v.shape != views[0].shape
        or v.shape[1] != 2
        or not len(v)
        for v in views
    ):
        raise ValueError("finite paired rows required")
    distances = {e: relative(run(views[e[0]], m), views[e[1]]) for e, m in maps.items()}
    votes = [
        sum(i in e and gap > 0.1 for e, gap in distances.items()) for i in range(len(views))
    ]
    rank = np.argsort(votes)
    if votes[rank[-1]] < 6 or votes[rank[-2]] > 3:
        return None
    c = int(rank[-1])
    x = np.vstack([run(views[a], m) for (a, b), m in maps.items() if b == c])
    y = np.tile(views[c], (len(x) // len(views[c]), 1))
    if not proper and np.linalg.cond(y) > 20:
        return None
    if np.linalg.norm(y) < 1e-6:
        return None
    u, _, t = np.linalg.svd(x.T @ y, full_matrices=False)
    if proper and np.linalg.det(u @ t) < 0:
        u[:, -1] *= -1
    q = u @ t
    if relative(x @ q, y) > 0.06:
        return None
    return c, q


@contextmanager
def reframe(nets, node, q, first="first", last="head"):
    if q.shape != (2, 2) or not np.allclose(q.T @ q, np.eye(2), atol=1e-6):
        raise ValueError("orthogonal frame required")
    with ExitStack() as st:
        for (a, b), m in nets.items():
            if node not in (a, b):
                continue
            s, k, _ = instruments(m)
            addr = parameter((first if a == node else last) + ".weight")
            old = s.read(addr)
            r = torch.as_tensor(q).to(old)
            st.enter_context(k.replace(addr, old @ r if a == node else r.T @ old))
        yield
