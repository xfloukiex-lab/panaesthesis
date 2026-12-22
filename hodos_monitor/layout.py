"""A prefill layout check complements per-row state checks. It cannot guarantee kernel identity."""

import hashlib

import torch


def layout(ids, mask, positions, capacity):
    """Fingerprint a dense padded prefill. Preserve other rows and mask values on strict replay."""
    if any(v.ndim != 2 or v.shape != ids.shape for v in (ids, mask, positions)):
        raise ValueError("expected aligned 2D prefill metadata")
    if (
        not ids.numel()
        or capacity < ids.size(1)
        or not ((mask == 0) | (mask == 1)).all()
        or not mask.any(1).all()
    ):
        raise ValueError("empty row, capacity or mask")

    def fingerprint(a):
        b = a.detach().cpu().contiguous()
        return hashlib.sha256(
            str(b.dtype).encode() + b.view(torch.uint8).numpy().tobytes()
        ).hexdigest()

    return dict(
        batch=ids.size(0),
        width=ids.size(1),
        capacity=capacity,
        padded=bool((mask == 0).any()),
        mask=fingerprint(mask),
        inputs=fingerprint(ids),
        positions=fingerprint(positions),
    )


def require_layout(expected, actual):
    if expected != actual:
        bad = sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k))
        raise ValueError("incompatible prefill layout " + ", ".join(bad))


def history_rows(histories, rows):
    """Make the selected integer histories comparable even before the first sample.
    Unselected rows are placeholders and must not be used for any other comparison.
    """
    rows = list(rows)
    if (
        not rows
        or len(set(rows)) != len(rows)
        or any(type(b) is not int or b < 0 or b >= len(histories) for b in rows)
    ):
        raise ValueError("history row index")
    n = len(histories[rows[0]])
    if any(
        len(histories[b]) != n or any(type(t) is not int or t < 0 for t in histories[b])
        for b in rows
    ):
        raise ValueError("invalid token history")
    h = torch.zeros(len(histories), n, dtype=torch.long)
    h[rows] = torch.tensor([histories[b] for b in rows], dtype=torch.long)
    return h
