"""Runtime-only, input-dependent blocking of an additive linear adapter.
For ordinary batched, single-input models with one call to the target per forward.
"""

from contextlib import contextmanager

import torch


@contextmanager
def block_adapter(scope, site, A, B, block_if):
    """Block rows where block_if(model_input) is true. No base writes."""
    layer = scope.modules[site]
    if not isinstance(layer, torch.nn.Linear) or layer is scope.model:
        raise ValueError("select a nested linear layer")
    if (
        A.ndim != 2
        or A.shape[1] != layer.in_features
        or B.shape != (layer.out_features, len(A))
    ):
        raise ValueError("factor shape")
    if not (torch.isfinite(A).all() and torch.isfinite(B).all()):
        raise ValueError("nonfinite factors")
    a = A.detach().to(layer.weight.device, torch.float32).clone()
    b = B.detach().to(layer.weight.device, torch.float32).clone()
    state = {}
    events = []

    def begin(m, args):
        state.clear()
        x = args[0]
        mask = block_if(x.detach().clone())
        if not torch.is_tensor(mask) or mask.dtype != torch.bool or mask.shape != (x.shape[0],):
            raise ValueError("one Boolean per batch row required")
        state["mask"] = mask.clone()

    def guard(m, args, y):
        mask = state.pop("mask", None)
        if mask is None or y.ndim != 2 or len(y) != len(mask):
            raise RuntimeError("unmatched call or batch layout")
        events.append(dict(blocked=int(mask.sum()), rows=len(mask)))
        delta = (args[0].float() @ a.T) @ b.T
        return torch.where(mask.to(y.device)[:, None], y, (y.float() + delta).to(y))

    def end(*_):
        state.clear()

    hooks = []
    try:
        hooks.append(scope.model.register_forward_pre_hook(begin))
        hooks.append(layer.register_forward_hook(guard))
        hooks.append(scope.model.register_forward_hook(end, always_call=True))
        yield events
    finally:
        for h in hooks:
            h.remove()
