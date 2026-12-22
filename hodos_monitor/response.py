"""Controlled replay of measured deviations on paired batch rows, without equation imports."""

from contextlib import contextmanager

import torch

from .layout import history_rows
from .live_controls import _install


@contextmanager
def hold_response(knife, site, triples, axis=-1, shift=17):
    """For each (untreated, clamped, rotated) row triple, clamp one response
    to untreated and rotate the other row's own clamp displacement.
    site.index acts after batch. Subsequent layers can see different inputs.
    Logging both norms exposes drift from nominal matching after the first site.
    """
    groups = [tuple(g) for g in triples]
    if not groups or any(
        len(g) != 3 or any(type(i) is not int or i < 0 for i in g) for g in groups
    ):
        raise ValueError("need nonnegative row triples")
    src, held, rot = zip(*groups)
    dest = held + rot
    if set(src) & set(dest) or len(dest) != len(set(dest)):
        raise ValueError("overlapping routes")
    if any(type(x) not in (slice, int) for x in site.index):
        raise ValueError("basic indexing required")
    records = []

    def replace(t, index):
        if not t.is_floating_point() or max(src + dest) >= len(t):
            raise ValueError("invalid batch or dtype")
        out = t.clone()
        for a, b, c in groups:
            ref = t[(a, *index)]
            left = t[(b, *index)]
            right = t[(c, *index)]
            if not ref.ndim or not -ref.ndim <= axis < ref.ndim or shift % ref.shape[axis] == 0:
                raise ValueError("nontrivial rotation required")
            delta = ref.float() - left.float()
            control = ref.float() - right.float()
            value = (right.float() + control.roll(shift, axis)).to(t)
            if not torch.isfinite(value).all() or not torch.isfinite(delta).all():
                raise ValueError("nonfinite response")
            out[(b, *index)] = ref
            out[(c, *index)] = value
            records.append(
                dict(
                    rows=[a, b, c],
                    clamp=float(delta.norm()),
                    rotation=float((value.float() - right.float()).norm()),
                    pre_gap=float((left.float() - right.float()).norm()),
                )
            )
        return out

    h = _install(knife.scope, site, replace)
    try:
        yield records
    finally:
        h.remove()


def verify_histories(cache, rows, histories, **state):
    """Fork audit, including a zero-token history before the first sample."""
    from .trials import verify_group

    rows = list(rows)
    return verify_group(cache, rows, history=history_rows(histories, rows), **state)
