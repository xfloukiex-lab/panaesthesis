"""Common operator addresses. No measurement imports, implicit training or persistence."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from .inspect_model import Hodoscope as BaseScope
from .live_controls import Hodophylax as BaseGuard
from .live_controls import Hodotome as BaseKnife
from .live_controls import Site, _install
from .state_ops import GateState, ReadState, WriteState


def parameter(path, index=()):
    module, _, leaf = path.rpartition(".")
    return Site(module, index, "param." + leaf)


def _path(site):
    return ".".join(filter(None, [site.module, site.signal[6:]]))


@dataclass(frozen=True)
class Edit:
    site: Site
    value: torch.Tensor
    reason: str = "manual"


class Hodoscope(ReadState, BaseScope):
    hidden = (
        "unexecuted branches",
        "private arithmetic inside fused kernels",
        "opaque operator state",
    )

    def read(self, site):
        if not site.signal.startswith("param."):
            raise TypeError("use observe for a live signal")
        return self.tensor(_path(site), site.index)

    @contextmanager
    def observe(self, sites):
        """A map of local labels to Site objects. Copy only selected slices, all calls."""
        store = {}
        targets = []
        for label, site in sites.items():
            if site.signal.startswith("param."):
                store[label] = [self.read(site)]
            else:
                targets.append((label, site))
                store[label] = []
        # Observe separate slices of one signal without overwriting any selection.
        handles = []

        def hook(label):
            def see(t, idx):
                store[label].append(t[idx].detach().cpu().clone())
                return t

            return see

        try:
            for label, site in targets:
                handles.append(_install(self, site, hook(label)))
            yield store
        finally:
            for h in handles:
                h.remove()


class Hodotome(WriteState, BaseKnife):
    def replace(self, site, value):
        if site.signal.startswith("param."):
            if not torch.is_tensor(value):
                value = torch.full_like(self.scope.read(site), value)
            return self.weight(_path(site), site.index, value)
        return super().replace(site, value)

    def apply(self, proposal):
        return self.replace(proposal.site, proposal.value)


class Hodophylax(GateState, BaseGuard):
    @contextmanager
    def block_where(self, target, predicate, *, logits=False):
        """Condition per element on this signal. No broadcasting. No saved change."""
        if target.signal.startswith("param."):
            raise ValueError("live target required")
        log = []

        def dispatch(t, idx):
            v = t[idx]
            if logits and (not t.is_floating_point() or t.ndim < 1):
                raise ValueError("floating class or vocabulary dimension required")
            mask = predicate(v.detach().clone())
            if not (
                isinstance(mask, torch.Tensor)
                and mask.dtype == torch.bool
                and mask.device == v.device
                and mask.shape == v.shape
            ):
                raise ValueError("same shape and device boolean block mask required")
            count = int(mask.sum())
            u = t
            if count:
                u = t.clone()
                u[idx] = v.masked_fill(mask, float("-inf") if logits else 0)
                if logits and not torch.isfinite(u).any(-1).all():
                    raise ValueError("cannot block all logits")
            log.append(dict(fired=count > 0, blocked=count, selected=v.numel()))
            return u

        handle = _install(self.scope, target, dispatch)
        try:
            yield log
        finally:
            handle.remove()

    @contextmanager
    def block(self, trigger, target, predicate, *, logits=False):
        if trigger.signal.startswith("param."):
            raise TypeError("trigger requires a live signal")
        if not target.signal.startswith("param."):
            with super().block(trigger, target, predicate, logits=logits) as log:
                yield log
            return
        m = self.scope.modules[target.module]
        if logits or not isinstance(m, torch.nn.Linear) or target.signal != "param.weight":
            raise TypeError("only dense Linear weight entries can be blocked dynamically")
        # The target computation sees the selected terms as zero. No tied storage is changed.
        state = {}
        events = []
        handles = []

        def reset(*_):
            state.clear()

        def watch(t, idx):
            state["fire"] = bool(predicate(t[idx].detach().clone()))
            return t

        def gate(layer, args, y):
            if "fire" not in state:
                raise RuntimeError("trigger did not precede target")
            events.append(dict(fired=state["fire"]))
            if not state["fire"]:
                return y
            w = layer.weight.detach().clone()
            w[target.index] = 0
            return torch.nn.functional.linear(args[0], w, layer.bias)

        try:
            handles.append(self.scope.model.register_forward_pre_hook(reset, prepend=True))
            handles.append(_install(self.scope, trigger, watch))
            handles.append(m.register_forward_hook(gate))
            yield events
        finally:
            for h in handles:
                h.remove()


def instruments(model):
    scope = Hodoscope(model)
    return scope, Hodotome(scope), Hodophylax(scope)
