"""Matched intervention support for Panaesthesis. Eager CPU, one owner per model."""

from contextlib import contextmanager

import torch

from .live_controls import Hodophylax, Hodotome


def _expand(obj, n):
    if isinstance(obj, dict):
        return {k: _expand(v, n) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return type(obj)(_expand(v, n) for v in obj)
    if torch.is_tensor(obj):
        if obj.device.type != "cpu":
            raise ValueError("CPU state required")
        if obj.ndim >= 2:
            if obj.shape[0] != 1:
                raise ValueError("source must contain one trajectory")
            return obj.expand(n, *obj.shape[1:]).clone().contiguous()
        return obj.clone()
    if isinstance(obj, (int, float, str, bool, torch.device, torch.dtype, type(None))):
        return obj
    raise TypeError("opaque state requires a model-specific handler")


def fork_state(state, cache_factory, n):
    """Load a private batch from a Qwen static one-trajectory fork. Use the same model and code."""
    if n < 1:
        raise ValueError("empty batch")
    c = cache_factory()
    if len(c.layers) != len(state["layers"]):
        raise ValueError("cache layout")
    for layer, values in zip(c.layers, state["layers"]):
        if not set(vars(layer)) <= set(values):
            raise ValueError("cache fields")
        if "max_cache_len" in values and layer.max_cache_len != values["max_cache_len"]:
            raise ValueError("cache length")
        vars(layer).update(_expand(values, n))
        if "batch_size" in values:
            layer.batch_size = n
    ids = state["ids"]
    pre = state["pre"]
    seen = _expand(state["seen"], n)
    u = state["uniform"]
    if not ids or state.get("position", len(ids) - 1) != len(ids) - 1:
        raise ValueError("position mismatch")
    if pre and ids[-len(pre) :] != pre:
        raise ValueError("history mismatch")
    if (
        seen.dtype != torch.bool
        or seen.ndim != 2
        or any(i < 0 or i >= seen.shape[-1] for i in ids)
    ):
        raise ValueError("token or vocabulary mismatch")
    for v in state["layers"]:
        length = v.get("cumulative_length", v.get("cumulative_length_linear"))
        if length is not None and int(length) != len(ids) - 1:
            raise ValueError("cache position mismatch")
    mask = torch.zeros_like(seen)
    mask[:, pre] = True
    if not torch.equal(mask, seen):
        raise ValueError("presence flags")
    if u.ndim != 1 or not ((u >= 0) & (u < 1)).all():
        raise ValueError("sampling draws")
    return dict(
        cache=c,
        histories=[list(ids) for _ in range(n)],
        seen=seen,
        draws=u.repeat(n, 1),
        next_input=torch.full((n, 1), ids[-1]),
        position=len(ids) - 1,
    )


@contextmanager
def switch_rows(knife, module, changes):
    """Use a selected Linear weight only where requested. Keep every other native output unchanged.
    changes maps batch row to effective weight. Exact no-ops bypass the alternate computation.
    """
    if not isinstance(knife, Hodotome):
        raise TypeError("Hodotome required")
    layer = knife.scope.modules[module]
    if not isinstance(layer, torch.nn.Linear):
        raise TypeError("requires Linear")
    active = {}
    for r, w in changes.items():
        if (
            type(r) is not int
            or r < 0
            or w.shape != layer.weight.shape
            or w.dtype != layer.weight.dtype
            or w.device != layer.weight.device
        ):
            raise ValueError("incompatible row or matrix")
        if not torch.isfinite(w).all():
            raise ValueError("nonfinite replacement")
        if not torch.equal(w, layer.weight):
            active[r] = w.detach().clone()

    def hook(layer, args, y):
        if args[0].ndim < 2 or any(i >= len(y) for i in changes):
            raise IndexError("batch row")
        if not active:
            return y
        result = y.clone()
        for r, w in active.items():
            result[r : r + 1] = torch.nn.functional.linear(args[0][r : r + 1], w, layer.bias)
        return result

    h = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


@contextmanager
def block_rows(guard, module, channels, predicate):
    """One Boolean per row from the live selected input. Pass rows keep their exact bytes."""
    if not isinstance(guard, Hodophylax):
        raise TypeError("Hodophylax required")
    layer = guard.scope.modules[module]
    events = []

    def pre(mod, args):
        x = args[0]
        if x.ndim != 3:
            raise ValueError("expected batch, time, channel")
        v = x[:, -1, channels]
        fire = predicate(v.detach().clone())
        if (
            not torch.is_tensor(fire)
            or fire.shape != (len(x),)
            or fire.dtype != torch.bool
            or fire.device != x.device
        ):
            raise ValueError("expected one boolean per row")
        events.append(fire.tolist())
        if not fire.any():
            return
        out = x.clone()
        out[:, -1, channels] = torch.where(fire[:, None], 0.0, v)
        return (out, *args[1:])

    h = layer.register_forward_pre_hook(pre)
    try:
        yield events
    finally:
        h.remove()


def null_rows(logits, draws, reference=0):
    """Use with duplicate untreated rows and matched history. Flag drift even before sampling differs."""
    if logits.ndim != 2 or draws.numel() != len(logits):
        raise ValueError("expected batch by vocabulary logits")
    if not torch.isfinite(logits).all():
        raise ValueError("run before output masking")
    draws = draws.reshape(-1)
    return dict(
        max_error=(logits - logits[reference]).abs().amax(-1).tolist(),
        changed=(draws != draws[reference]).tolist(),
    )


@contextmanager
def switch_groups(knife, module, groups, *, strict=True):
    """Same-width row groups for Linear interventions. None explicitly recomputes native weights.
    Check equivalence on every input. Fail closed on drift unless diagnostic mode is requested.
    """
    if not isinstance(knife, Hodotome):
        raise TypeError("Hodotome required")
    layer = knife.scope.modules[module]
    if not isinstance(layer, torch.nn.Linear):
        raise TypeError("requires Linear")
    used = set()
    active = []
    width = None
    for rows, w in groups:
        ix = list(rows)
        if (
            not ix
            or any(type(i) is not int or i < 0 for i in ix)
            or used.intersection(ix)
            or len(ix) != len(set(ix))
        ):
            raise ValueError("bad rows")
        if width is not None and width != len(ix):
            raise ValueError("mixed group widths")
        width = len(ix)
        used.update(ix)
        if w is not None:
            if (
                w.shape != layer.weight.shape
                or w.dtype != layer.weight.dtype
                or w.device != layer.weight.device
                or not torch.isfinite(w).all()
            ):
                raise ValueError("invalid weights")
            w = w.detach().clone()
        active.append((ix, w))
    if not active:
        raise ValueError("empty trial")
    report = {"calls": 0, "width": width, "max_native_error": 0.0, "max_edit_error": 0.0}

    def apply(mod, args, y):
        x = args[0]
        linear = torch.nn.functional.linear
        if x.ndim < 2 or max(used) >= len(y):
            raise IndexError("batch")
        out = y.clone()
        report["calls"] += 1
        for ix, w in active:
            native = linear(x[ix], layer.weight, layer.bias)

            def check(a, b, key):
                delta = float((a.detach().float() - b.detach().float()).abs().max())
                report[key] = max(delta, report[key])
                if strict and not torch.equal(a, b):
                    raise RuntimeError("Linear batch arithmetic drift at " + module + " " + key)

            check(native, y[ix], "max_native_error")
            if w is not None:
                changed = linear(x[ix], w, layer.bias)
                check(changed, linear(x, w, layer.bias)[ix], "max_edit_error")
                out[ix] = changed
            else:
                out[ix] = native
        return out

    h = layer.register_forward_hook(apply)
    try:
        yield report
    finally:
        h.remove()
