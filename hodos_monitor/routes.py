"""Scoped live row substitutions and explicitly destructive disposable-cache edits."""

from contextlib import contextmanager

import torch

from .live_controls import _install
from .state_ops import resolve


def _checked(old, v):
    if not torch.is_tensor(v) or old.shape != v.shape or old.device != v.device:
        raise ValueError("replacement shape or device")
    v = v.detach().to(old)
    if not torch.isfinite(v).all():
        raise ValueError("nonfinite after casting")
    return v


@contextmanager
def route(knife, site, rows):
    """Map target to source row at a selected consumer input or producer output.
    site.index addresses dimensions AFTER batch. Reads are simultaneous.
    """
    rows = dict(rows)
    if not rows or any(type(i) is not int or i < 0 for i in (*rows, *rows.values())):
        raise ValueError("rows")
    log = []

    def apply(t, idx):
        if not t.ndim or max(*rows, *rows.values()) >= len(t):
            raise IndexError("row")
        dest = (list(rows), *idx)
        src = (list(rows.values()), *idx)
        if any(type(x) not in (slice, int) for x in idx):
            raise ValueError("basic indexing only")
        z = t.clone()
        a = t[dest]
        b = _checked(a, t[src])
        z[dest] = b
        log.append(int((a != b).sum()))
        return z

    h = _install(knife.scope, site, apply)
    try:
        yield log
    finally:
        h.remove()


def edit_fork(knife, cache, changes, *, disposable=False):
    """Commit selected cache slices to a private child. No rewind. One selection per tensor.
    Each pair is a Site and a function of a private snapshot. No broadcast.
    """
    if disposable is not True:
        raise ValueError("private disposable state required")
    pending = []
    seen = set()
    for site, fn in changes:
        t = resolve(knife.scope, cache, site)
        addr = t.untyped_storage().data_ptr()
        if addr in seen:
            raise ValueError("combine selections on one storage")
        seen.add(addr)
        old = t[site.index].detach().clone()
        new = _checked(old, fn(old.clone())).clone()
        pending.append((t, site.index, old, new))
    if not pending:
        raise ValueError("no edits")
    with torch.no_grad():
        try:
            for t, idx, old, new in pending:
                t[idx] = new
                if not torch.equal(t[idx], new):
                    raise RuntimeError("ambiguous index")
        except BaseException:
            for t, idx, old, new in pending:
                t[idx] = old
            raise
    return [int((old != new).sum()) for t, idx, old, new in pending]
