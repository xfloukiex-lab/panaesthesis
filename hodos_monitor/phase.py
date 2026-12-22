"""One reversible readout contribution confined to explicitly delimited phases."""

from contextlib import contextmanager

import torch


@contextmanager
def phase_readout(scope, name, opening, closing, delta, enabled=None):
    """One context per independent generation. Fixed batch order, no beams.
    Observes the input tokens of each forward. Changes only the last logit position.
    Does not suppress the base network's own closing prediction or write tied embeddings.
    """
    model = scope.model
    layer = scope.modules[name]
    if (
        model.training
        or not isinstance(layer, torch.nn.Linear)
        or delta.shape != (layer.in_features,)
        or not torch.isfinite(delta).all()
        or opening == closing
        or min(opening, closing) < 0
        or max(opening, closing) >= layer.out_features
    ):
        raise ValueError("expected eval model, valid markers and one finite direction")
    v = delta.detach().to(layer.weight.device, torch.float32).clone()
    active = None
    logs = []
    pending = False

    def enter(mod, args, kwargs):
        nonlocal active, pending
        tokens = kwargs.get("input_ids", args[0] if args else None)
        if tokens is None or tokens.ndim != 2 or not tokens.size(1) or pending:
            raise ValueError("require one call per step with input ids")
        if active is None:
            active = torch.zeros(len(tokens), device=tokens.device, dtype=torch.bool)
        if len(active) != len(tokens):
            raise ValueError("batch size changed")
        if enabled is not None and (
            enabled.shape != active.shape or enabled.dtype != torch.bool
        ):
            raise ValueError("enable mask")
        pos = torch.arange(1, tokens.size(1) + 1, device=tokens.device)
        start = ((tokens == opening) * pos).amax(1)
        end = ((tokens == closing) * pos).amax(1)
        active = torch.where(start == end, active, start > end)
        pending = True

    def modify(mod, args, y):
        nonlocal pending
        if not pending or y.ndim != 3 or len(active) != len(y):
            raise ValueError("unsupported output layout")
        pending = False
        take = active if enabled is None else active & enabled.to(active.device)
        logs.append(take.detach().cpu().clone())
        if not take.any():
            return y
        change = (args[0][:, -1].float() * v).sum(-1)
        z = y.clone()
        z[take, -1, closing] = (y[take, -1, closing].float() + change[take]).to(y)
        return z

    handles = []
    try:
        handles.append(model.register_forward_pre_hook(enter, with_kwargs=True))
        handles.append(layer.register_forward_hook(modify))
        yield logs
    finally:
        for h in handles:
            h.remove()
