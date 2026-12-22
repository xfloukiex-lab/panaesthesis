"""Optional prefix evidence. No model mutation, training, labels from test data, or field dependency."""

from dataclasses import dataclass

import numpy as np


def duplicate_rate(tokens, n):
    """Fraction of completed n-grams with a disjoint earlier occurrence."""
    if n < 1:
        raise ValueError("positive n required")
    first = {}
    hits = 0
    for i in range(len(tokens) - n + 1):
        k = tuple(tokens[i : i + n])
        if i - first.setdefault(k, i) >= n:
            hits += 1
    return hits / max(1, len(tokens) - n + 1)


def recurrent_suffix(tokens, n=12):
    if n < 1:
        raise ValueError("positive n required")
    return len(tokens) >= 2 * n and any(
        tokens[j : j + n] == tokens[-n:] for j in range(len(tokens) - 2 * n + 1)
    )


def normalized(x):
    a = np.asarray(x, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite")
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


@dataclass(frozen=True)
class Contrast:
    center: np.ndarray
    normal: np.ndarray

    def evidence(self, values):
        x = np.asarray(values, dtype=float)
        if x.shape[1:] != self.center.shape or not np.isfinite(x).all():
            raise ValueError("input shape or value")
        return np.sum((x - self.center) * self.normal, axis=-1)

    def score(self, values):
        return self.evidence(values).reshape(len(values), -1).sum(-1)


def difference(good, bad, writers=None):
    """Midpoint and unit direction per signal from two sets of observations.
    For writer attribution supply (good_writes,bad_writes) as a separate pair.
    """
    g, b = map(lambda a: np.asarray(a, dtype=float), (good, bad))
    if g.ndim < 2 or g.shape[1:] != b.shape[1:] or not len(g) or not len(b):
        raise ValueError("two matched feature spaces required")
    vec = normalized(b.mean(0) - g.mean(0))
    if writers is not None:
        y, z = map(np.asarray, writers)
        if y.shape != g.shape or z.shape != b.shape:
            raise ValueError("mismatched writes")
        g, b = y, z
    center = (g.mean(0) + b.mean(0)) * 0.5
    if not np.isfinite(center).all():
        raise ValueError("invalid center")
    return Contrast(center, vec)


def decide(score, threshold, eligible=True):
    """Explicit abstention on missing scores, invalid thresholds and ties."""
    return bool(
        eligible and np.isfinite(score) and np.isfinite(threshold) and score > threshold
    )
