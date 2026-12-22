"""Branch a padded CPU StaticCache after prefill. Never reuse the post-intervention cache."""

from contextlib import contextmanager

import torch


def _rows(value, index, b):
    if torch.is_tensor(value):
        if value.device.type != "cpu":
            raise ValueError("CPU only")
        if value.ndim < 2:
            return value.clone()
        if len(value) != b:
            raise ValueError("cache batch axis unknown")
        return value.index_select(0, index).contiguous()
    if type(value) is dict:
        return {k: _rows(v, index, b) for k, v in value.items()}
    if isinstance(value, (bool, str, int, float, torch.device, torch.dtype, type(None))):
        return value
    raise TypeError("unknown state member")


def branches(st, create, arms):
    """Qwen3.5 static cache. Prefix mask covers the held input. No sampling draws consumed."""
    b = len(st["ids"])
    ix = torch.arange(b).repeat_interleave(arms)
    if arms < 1 or b < 1:
        raise ValueError("empty fork")
    mask = st["mask"]
    width = mask.size(1)
    if (
        mask.shape != (b, width)
        or st["draws"].shape[0] != b
        or not ((st["draws"] >= 0) & (st["draws"] < 1)).all()
    ):
        raise ValueError("invalid state")
    check = torch.zeros_like(st["seen"])
    if len(st["pre"]) != b:
        raise ValueError("prefix count mismatch")
    for i, (ids, p) in enumerate(zip(st["ids"], st["pre"])):
        if (
            not ids
            or (p and ids[-len(p) :] != p)
            or not torch.equal(mask[i], (torch.arange(width) >= width - len(ids)).long())
            or len(ids) > width
        ):
            raise ValueError("prefix or pad mismatch")
        if min(ids) < 0 or max(ids) >= check.shape[1]:
            raise ValueError("vocabulary mismatch")
        check[i, p] = True
    if not torch.equal(check, st["seen"]):
        raise ValueError("presence mismatch")
    c = create()
    if len(c.layers) != len(st["layers"]):
        raise ValueError("layout mismatch")
    for layer, v in zip(c.layers, st["layers"]):
        if not set(vars(layer)) <= set(v):
            raise ValueError("cache fields")
        if "cumulative_length_linear" in v and int(v["cumulative_length_linear"]) != width - 1:
            raise ValueError("linear cache offset")
        if "max_cache_len" in v and (
            layer.max_cache_len != v["max_cache_len"]
            or int(v["cumulative_length"]) != width - 1
        ):
            raise ValueError("cache offset")
        vars(layer).update(_rows(v, ix, b))
        if "batch_size" in v:
            layer.batch_size = len(ix)
    return (
        c,
        torch.tensor([[st["ids"][i][-1]] for i in ix.tolist()]),
        mask[ix],
        mask.sum(-1, keepdim=True)[ix] - 1,
        check[ix],
        st["draws"][ix],
    )


@contextmanager
def change_rows(knife, name, ops):
    """Apply vector-valued operations only to selected final positions. No extra Linear call."""
    from .live_controls import Hodotome

    if not isinstance(knife, Hodotome):
        raise TypeError("expected Hodotome")

    def hook(layer, args, y):
        if y.ndim != 3:
            raise ValueError("requires batch,time,feature")
        if not ops:
            return y
        z = y.clone()
        for i, op in ops.items():
            if not 0 <= i < len(y):
                raise IndexError(i)
            v = op(y[i, -1].detach().clone())
            if v.shape != y[i, -1].shape or not torch.isfinite(v).all():
                raise ValueError("invalid substitution")
            candidate = v.to(y)
            if not torch.isfinite(candidate).all():
                raise ValueError("substitution overflows output dtype")
            z[i, -1] = candidate
        return z

    h = knife.scope.modules[name].register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def first_repeat(ids, n=12, occurrence=3):
    """First completed recurrence. No retroactive choice of most frequent phrase."""
    if n <= 0 or occurrence < 2:
        raise ValueError("invalid criterion")
    pos = {}
    for i in range(len(ids) - n + 1):
        times = pos.setdefault(tuple(ids[i : i + n]), [])
        if not times or i >= times[-1] + n:
            times.append(i)
        if len(times) == occurrence:
            return times
    return []


def verify_group(cache, rows, **states):
    """Reject a mismatched live fork before action. Compare all visible batched CPU state exactly.
    Callers must supply history, draw schedule and presence flags alongside current inputs.
    """
    import hashlib

    if len(rows) < 2 or len(set(rows)) != len(rows) or min(rows) < 0:
        raise ValueError("distinct rows required")
    if (
        not {"history", "draws", "seen", "input_ids", "attention_mask", "position_ids"}
        <= states.keys()
    ):
        raise ValueError("incomplete state")
    n = len(states["input_ids"])
    digest = hashlib.sha256()
    count = 0

    def check(v, key):
        nonlocal count
        digest.update(key.encode())
        if torch.is_tensor(v):
            if v.device.type != "cpu":
                raise TypeError("cpu only")
            if v.ndim >= 2:
                if len(v) != n:
                    raise ValueError("unknown batch layout " + key)
                b = v[rows[0]]
                for i in rows[1:]:
                    if not torch.equal(v[i], b):
                        raise ValueError("diverged " + key)
                v = b
                count += 1
            digest.update(str((v.shape, v.dtype)).encode())
            digest.update(
                v.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            )
        elif isinstance(v, dict):
            for k, w in sorted(v.items()):
                check(w, key + "." + str(k))
        elif isinstance(v, (bool, int, float, torch.device, torch.dtype, str, type(None))):
            digest.update(repr(v).encode())
        else:
            raise TypeError("opaque field " + key)

    for k, v in states.items():
        if not torch.is_tensor(v) or v.ndim < 2:
            raise ValueError("state must be batched")
        check(v, k)
    expected = states["attention_mask"].size(-1) - states["input_ids"].size(-1)
    for i, layer in enumerate(cache.layers):
        for key in ["cumulative_length_linear", "cumulative_length"]:
            offset = getattr(layer, key, None)
            if offset is not None and not callable(offset) and int(offset) != expected:
                raise ValueError(f"stale cache position in layer {i}")
        check(vars(layer), str(i))
    return dict(sha256=digest.hexdigest(), batched_fields=count, rows=list(rows))
