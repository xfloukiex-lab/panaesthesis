"""Inspect and transplant cache rows only on private execution branches.
Call before reading the next input, not on a cache shared with the source run.
"""

from contextlib import contextmanager

import torch

from .inspect_model import info
from .live_controls import Site


def components(scope, cache, prefix):
    """A declared layer-to-cache mapping is required. Unknown fields stay unobserved."""
    for i, layer in enumerate(cache.layers):
        name = f"{prefix}.{i}" if prefix else str(i)
        if name not in scope.modules:
            raise KeyError(name)
        for attr in ("keys", "values", "recurrent_states", "conv_states"):
            v = getattr(layer, attr, None)
            items = v.items() if isinstance(v, dict) else [(None, v)]
            for key, t in items:
                if torch.is_tensor(t):
                    path = "cache." + attr + ("" if key is None else "." + str(key))
                    yield Site(name, (), path), t


class ReadState:
    def cache_sites(self, cache, prefix):
        return {site: info(t) for site, t in components(self, cache, prefix)}

    def cache_read(self, cache, site):
        return resolve(self, cache, site)[site.index].detach().cpu().clone()


def resolve(scope, cache, site):
    root, _, i = site.module.rpartition(".")
    if not i.isdigit():
        raise ValueError("numeric layer index required")
    return dict(components(scope, cache, root))[Site(site.module, (), site.signal)]


class WriteState:
    @contextmanager
    def cache_replace(self, cache, site, value):
        """Temporary test only. Do not advance cache inside this context."""
        t = resolve(self.scope, cache, site)
        old = t[site.index].clone()
        if not torch.is_tensor(value):
            value = torch.full_like(old, value)
        if value.shape != old.shape or not torch.isfinite(value).all():
            raise ValueError("invalid cache value")
        try:
            with torch.no_grad():
                t[site.index] = value.to(t)
            yield
        finally:
            with torch.no_grad():
                t[site.index] = old
            if not torch.equal(t[site.index], old):
                raise RuntimeError("cache restoration")

    def transplant(self, cache, sites, rows):
        """Simultaneous mapping target row -> donor row. Changes remain in disposable child state.
        The operator must check matching histories, masks, positions and draws first.
        """
        if not rows or not sites:
            raise ValueError("empty operation")
        if any(type(r) is not int or r < 0 for r in (*rows, *rows.values())):
            raise ValueError("invalid row")
        if any(s.index for s in sites) or len(set(sites)) != len(sites):
            raise ValueError("use distinct full sites")
        tensors = [resolve(self.scope, cache, s) for s in sites]
        if any(t.ndim < 2 or len(t) <= max(*rows, *rows.values()) for t in tensors):
            raise IndexError("row or layout")
        # Stage all donor rows before the first write, including reciprocal swaps.
        old = []
        new = []
        for t in tensors:
            old.append(t[list(rows)])
            new.append(t[list(rows.values())])
        with torch.no_grad():
            try:
                for t, v in zip(tensors, new):
                    t[list(rows)] = v
            except BaseException:
                for t, v in zip(tensors, old):
                    t[list(rows)] = v
                raise
        return [int((a != b).count_nonzero()) for a, b in zip(old, new)]


class GateState:
    @contextmanager
    def cache_block(self, cache, site, predicate):
        """Inspect a predicate on a copy, zero the stored slice if true. No advancement here."""
        t = self.scope.cache_read(cache, site)
        if bool(predicate(t.clone())):
            knife = WriteState()
            knife.scope = self.scope
            with knife.cache_replace(cache, site, 0):
                yield True
        else:
            yield False
