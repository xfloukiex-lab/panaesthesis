"""Inference-time transfer. CPU, exclusive eval mode, untied Linear writers."""

from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .access import instruments, parameter


def component(source, target):
    """Leading term of target minus source, returning [1,in] and [out,1]."""
    if (
        source.ndim != 2
        or source.shape != target.shape
        or not torch.isfinite(target).all()
        or not torch.isfinite(source).all()
    ):
        raise ValueError("two aligned matrices required")
    delta = target.float() - source.float()
    if not delta.any():
        raise ValueError("zero difference")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(34576)
        u, h, t = torch.svd_lowrank(delta, q=min(5, *delta.shape), niter=3)
    return (t.T[:1].clone().contiguous(), (u[:, :1] * h[0]).contiguous()), float(
        (h[0] / delta.norm()).square()
    )


def filename(path):
    p = Path(path)
    return p if p.suffix == ".safetensors" else Path(str(p) + ".safetensors")


def save(path, weights):
    p = filename(path)
    if p.exists():
        raise FileExistsError(p)
    if not weights:
        raise ValueError("empty proposal")
    p.parent.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, (a, b) in weights.items():
        for key, value in (("A", a), ("B", b)):
            tensors[name + "." + key] = value.detach().float().contiguous().clone()
    save_file(tensors, str(p))


def read_factors(path):
    w = load_file(str(filename(path)), device="cpu")
    sites = sorted({n[:-2] for n in w})
    if not w or set(w) != {n + "." + suffix for n in sites for suffix in ("A", "B")}:
        raise ValueError("unpaired factors")
    return {n: (w[n + ".A"], w[n + ".B"]) for n in sites}


def check(layer, a, b):
    if (
        not isinstance(layer, torch.nn.Linear)
        or a.ndim != 2
        or a.size(1) != layer.in_features
        or b.shape != (layer.out_features, len(a))
        or not len(a)
    ):
        raise ValueError("invalid linear site")
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("nonfinite factor")


@contextmanager
def apply(model, path):
    """Merge temporarily through Hodotome. Refuse aliases, restore on exceptions."""
    if model.training:
        raise ValueError("eval mode required")
    weights = path if isinstance(path, dict) else read_factors(path)
    if not weights:
        raise ValueError("empty proposal")
    s, k, _ = instruments(model)
    original = []
    ptrs = [
        p.untyped_storage().data_ptr()
        for _, p in list(model.named_parameters(remove_duplicate=False))
        + list(model.named_buffers(remove_duplicate=False))
    ]
    with ExitStack() as st:
        for n, (a, b) in weights.items():
            layer = s.modules[n]
            check(layer, a, b)
            if ptrs.count(layer.weight.untyped_storage().data_ptr()) != 1:
                raise ValueError("shared storage")
            addr = parameter(n + ".weight")
            old = s.read(addr)
            target = (old.float() + b.float() @ a.float()).to(old)
            original.append((addr, old))
            st.enter_context(k.replace(addr, target))
        yield original


def response(model, factors, call, positive, negative):
    """Derivative of per-example logit contrast along each supplied weight change."""
    if model.training:
        raise ValueError("eval mode required")
    flags = [p.requires_grad for p in model.parameters()]
    used = set()
    try:
        model.requires_grad_(False)
        with torch.enable_grad(), ExitStack() as st:
            theta = torch.zeros(len(factors), len(positive), requires_grad=True)

            def op(j, a, b):
                def add(mod, args, y):
                    if j in used or y.ndim != 3 or len(y) != len(positive):
                        raise ValueError("require single use per forward")
                    used.add(j)
                    delta = (args[0].detach().float() @ a.T) @ b.T
                    return (y.float() + theta[j, :, None, None] * delta).to(y)

                return add

            for j, (n, (a, b)) in enumerate(factors.items()):
                layer = model.get_submodule(n)
                check(layer, a, b)
                st.callback(layer.register_forward_hook(op(j, a, b)).remove)
            z = call().float()
            if len(used) != len(factors) or z.ndim != 2:
                raise ValueError("unobserved layer or logit layout")
            margin = z.gather(1, positive[:, None]) - z.gather(1, negative[:, None])
            grad = torch.autograd.grad(margin.sum(), theta)[0]
            if not torch.isfinite(grad).all():
                raise ValueError("nonfinite derivative")
            return grad.detach(), margin.detach().flatten()
    finally:
        for p, f in zip(model.parameters(), flags):
            p.requires_grad_(f)


def align_readout(keys, protected, readout, source, target, rms):
    """Transport output contrasts through a recipient residual writer.

    keys and protected are inputs of the same final writer. For each input
    readout holds the recipient output rows for shared observables, including
    normalization gains. Use source and target scores in the same order.
    Treat the recipient RMS as locally fixed. Returns CPU factors A,B for
    W+B@A. No optimization loop, model inference or persistence here.
    """
    args = keys, protected, readout, source, target, rms
    if any(
        not torch.is_tensor(x) or not x.is_floating_point() or not torch.isfinite(x).all()
        for x in args
    ):
        raise ValueError("finite floats required")
    if (
        keys.ndim != 2
        or protected.ndim != 2
        or keys.shape[1] != protected.shape[1]
        or not len(keys)
    ):
        raise ValueError("key layout")
    if (
        source.ndim != 2
        or len(source) != len(keys)
        or source.shape[1] < 2
        or target.shape != source.shape
        or readout.ndim != 3
        or readout.shape[:2] != source.shape
        or rms.shape != (len(keys),)
        or (rms <= 0).any()
    ):
        raise ValueError("contrast layout")
    with torch.no_grad():
        x, q, w, s, t, r = [v.detach().double().cpu() for v in args]
        K = torch.cat([x, q])
        rhs = torch.eye(len(K), len(x), dtype=x.dtype)
        A = (torch.linalg.pinv(K, rtol=1e-7) @ rhs).T
        if (K @ A.T - rhs).abs().max() > 1.0e-4:
            raise ValueError("conflicting or ill-conditioned keys")
        w = w - w.mean(dim=1, keepdim=True)
        d = (t - s) * r[:, None]
        d = d - d.mean(dim=1, keepdim=True)
        y = (torch.linalg.pinv(w, rtol=1e-7) @ d.unsqueeze(-1)).squeeze(-1)
        if (torch.einsum("nkd,nd->nk", w, y) - d).abs().max() > 1e-5 * d.abs().max().clamp_min(
            1
        ):
            raise ValueError("incompatible readout")
        return A.float().contiguous(), y.T.float().contiguous()


def fixed_left_padding(ids, mask, width, pad_id):
    """Preserve a recorded prefill width for matched CPU experiments.

    No truncation, no repacking a cache. Use before allocating fresh state.
    Caller must also match the batch size, order, positions, dtype and kernels.
    """
    if (
        ids.ndim != 2
        or ids.shape != mask.shape
        or type(width) is not int
        or width < ids.shape[1]
    ):
        raise ValueError("invalid batch or narrower requested width")
    if (
        not ((mask == 0) | (mask == 1)).all()
        or (mask[:, 1:].long() < mask[:, :-1].long()).any()
        or not mask.any(1).all()
    ):
        raise ValueError("expected contiguous left padding")
    if (ids[~mask.bool()] != pad_id).any():
        raise ValueError("wrong pad ID")
    pad = (width - ids.shape[1], 0)
    return torch.nn.functional.pad(ids, pad, value=pad_id), torch.nn.functional.pad(
        mask, pad, value=0
    )
