"""Two distinct Panaesthesis runtime operations. One model, one caller, scoped hooks."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from .inspect_model import Inspection


@dataclass(frozen=True)
class Site:
    module: str
    index: tuple = ()
    signal: str = "out"  # out, out.N for tuples, in.N for positional tensors


def _install(m, site, func, pre=False):
    mod = m.modules[site.module]

    def edit(t):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"Not a tensor at {site}")
        return func(t, site.index)

    if site.signal == "out":
        return mod.register_forward_hook(lambda _, args, y: edit(y), prepend=pre)
    kind, idx = site.signal.split(".")
    j = int(idx)

    def put(t):
        if type(t) not in (tuple, list):
            raise TypeError("Requires plain tuple or list")
        new = edit(t[j])
        if new is t[j]:
            return t
        a = list(t)
        a[j] = new
        return type(t)(a)

    if kind == "in":
        return mod.register_forward_pre_hook(lambda _, args: put(args), prepend=pre)
    if kind == "out":
        return mod.register_forward_hook(lambda _, args, y: put(y), prepend=pre)
    raise ValueError(site.signal)


def _copy_with(t, idx, value):
    u = t.clone()
    if isinstance(value, torch.Tensor):
        if value.shape != t[idx].shape:
            raise ValueError("replacement must match selected shape")
        value = value.to(t)
        if not torch.isfinite(value).all():
            raise ValueError("nonfinite signal replacement in destination dtype")
    u[idx] = value
    return u


class Hodotome:
    """Manual, unconditional cuts or substitutions. No state is written to a checkpoint."""

    def __init__(self, scope: Inspection):
        self.scope = scope

    @contextmanager
    def replace(self, site, value):
        log = []

        def op(t, idx):
            u = _copy_with(t, idx, value)
            log.append(dict(changed=int((t[idx] != u[idx]).sum()), selected=t[idx].numel()))
            return u

        h = _install(self.scope, site, op, True)
        try:
            yield log
        finally:
            h.remove()

    def cut(self, site):
        return self.replace(site, 0.0)

    def weight(self, name, index, value):
        return self.scope.intervene(name, index, value)


class Hodophylax:
    """Only blocks a target when a predicate on a live signal in this forward is true.
    Tensor blocks set the selected signal to zero. Logit blocks exclude token(s) with -inf.
    Trigger is never carried across calls. Predicate returns one bool per forward, not per row.
    """

    def __init__(self, scope: Inspection):
        self.scope = scope

    @contextmanager
    def block(self, trigger, target, predicate, *, logits=False):
        state = {}
        log = []
        handles = []

        def reset(mod, args):
            state.clear()

        def watch(t, idx):
            state["fire"] = bool(predicate(t[idx].detach().clone()))
            return t

        def apply(t, idx):
            if "fire" not in state:
                raise RuntimeError("trigger must execute before target in each forward")
            fire = state["fire"]
            u = _copy_with(t, idx, float("-inf") if logits else 0.0) if fire else t
            if logits and fire and not torch.isfinite(u).any(-1).all():
                raise ValueError("cannot block all logits")
            log.append(
                dict(fired=fire, selected=t[idx].numel(), changed=int((u[idx] != t[idx]).sum()))
            )
            return u

        try:
            handles.append(self.scope.model.register_forward_pre_hook(reset, prepend=True))
            handles.append(_install(self.scope, trigger, watch))
            handles.append(_install(self.scope, target, apply))
            yield log
        finally:
            for h in handles:
                h.remove()
