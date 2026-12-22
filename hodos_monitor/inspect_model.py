"""Panaesthesis whole-model inspection for PyTorch. No dense parameter or pair collection by default.
Use with a TorchModuleAdapter or a bare module.
"""

import argparse
import json
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import torch

from .adapters import TorchModuleAdapter


def splitpath(name):
    module, _, leaf = name.rpartition(".")
    return module, leaf


def info(t):
    return dict(shape=list(t.shape), dtype=str(t.dtype), device=str(t.device), numel=t.numel())


def walk(x, prefix):
    if isinstance(x, torch.Tensor):
        yield prefix, x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from walk(v, prefix + "." + str(k))
    elif isinstance(x, (list, tuple)):
        for k, v in enumerate(x):
            yield from walk(v, prefix + "." + str(k))
    elif x is not None:
        yield prefix, x


class Inspection:
    """Reference model tensors lazily. Return independent snapshots on request."""

    def __init__(self, model):
        self.adapter = model if isinstance(model, TorchModuleAdapter) else None
        self.model = model.module if self.adapter is not None else model
        if not isinstance(self.model, torch.nn.Module):
            raise TypeError("PyTorch model required")
        self.modules = dict(self.model.named_modules(remove_duplicate=False))

    def inventory(self):
        modules = {
            n: dict(
                type=type(m).__name__,
                parent=splitpath(n)[0] if n else None,
                parameters=[],
                buffers=[],
            )
            for n, m in self.modules.items()
        }
        names = {}
        storages = {}
        tensors = {}
        for kind, it in [
            ("parameter", self.model.named_parameters),
            ("buffer", self.model.named_buffers),
        ]:
            for name, t in it(remove_duplicate=False):
                parent, leaf = splitpath(name)
                modules[parent][kind + "s"].append(name)
                actual = names.setdefault(id(t), name)
                storage = None
                if t.device.type != "meta" and t.layout == torch.strided and t.numel():
                    storage = storages.setdefault(
                        (str(t.device), t.untyped_storage().data_ptr()), name
                    )
                tensors[name] = dict(
                    **info(t),
                    kind=kind,
                    owner=parent,
                    owner_type=modules[parent]["type"],
                    canonical=actual,
                    storage_group=storage,
                    requires_grad=t.requires_grad,
                    persistent=(
                        kind == "parameter"
                        or leaf not in self.modules[parent]._non_persistent_buffers_set
                    ),
                )
        return dict(modules=modules, tensors=tensors)

    def tensor(self, name, index=()):
        parent, leaf = splitpath(name)
        mod = self.modules[parent]
        t = mod._parameters.get(leaf)
        if t is None:
            t = mod._buffers.get(leaf)
        if t is None:
            raise KeyError(name)
        return t.detach()[index].to(device="cpu", copy=True).contiguous()

    def adapter_forward(self, x):
        if self.adapter is None:
            raise TypeError("Supply an existing TorchModuleAdapter")
        return self.adapter.forward(x)

    @contextmanager
    def watch(self, select=None, modules=None):
        """Stream metadata at module boundaries, copy only precisely selected signal slices.
        select maps (module, signal, zero-based call) to a tensor index. Names use
        in.0, kw.input_ids, out, out.0, out.logits, etc. No hook inside a functional op.
        """
        select = {} if select is None else select
        rows = []
        values = {}
        counts = defaultdict(int)
        handles = []
        stack = defaultdict(list)
        targets = self.modules if modules is None else {n: self.modules[n] for n in modules}
        observed = set()

        def record(name, call, x, prefix):
            for signal, t in walk(x, prefix):
                key = (name, signal, call)
                is_tensor = isinstance(t, torch.Tensor)
                desc = info(t) if is_tensor else dict(python_type=type(t).__name__)
                rows.append(dict(module=name, call=call, signal=signal, **desc))
                if is_tensor and key in select:
                    values[key] = (
                        t.detach()[select[key]].to(device="cpu", copy=True).contiguous()
                    )

        def pre(name):
            def hook(mod, args, kwargs):
                n = counts[name]
                counts[name] += 1
                stack[name].append(n)
                record(name, n, args, "in")
                record(name, n, kwargs, "kw")

            return hook

        def post(name):
            def hook(mod, args, kwargs, y):
                record(name, stack[name].pop(), y, "out")

            return hook

        try:
            for name, mod in targets.items():
                # A shared object has no recoverable call-site identity. Every selected
                # alias exposes the same calls and occurrence numbers, never a guessed path.
                if id(mod) in observed and not any(k[0] == name for k in select):
                    continue
                observed.add(id(mod))
                handles.append(mod.register_forward_pre_hook(pre(name), with_kwargs=True))
                handles.append(mod.register_forward_hook(post(name), with_kwargs=True))
            yield rows, values, counts
        finally:
            for handle in handles:
                handle.remove()

    @contextmanager
    def intervene(self, name, index, replacement):
        """Temporary weight write. Aliases share this edit. Use with exclusive model access."""
        old = self.tensor(name, index)
        parent, leaf = splitpath(name)
        w = self.modules[parent]._parameters[leaf]
        if old.shape != replacement.shape:
            raise ValueError("shape mismatch")
        if not torch.isfinite(replacement).all():
            raise ValueError("nonfinite replacement")
        candidate = replacement.to(w)
        if not torch.isfinite(candidate).all():
            raise ValueError("replacement overflows destination dtype")
        try:
            with torch.no_grad():
                w[index] = candidate
            yield
        finally:
            with torch.no_grad():
                w[index] = old.to(w)
            if not torch.equal(self.tensor(name, index), old):
                raise RuntimeError("restoration failed")


def parse_index(s):
    def one(t):
        if ":" not in t:
            return int(t)
        parts = t.split(":")
        if len(parts) > 3:
            raise ValueError("invalid slice")
        return slice(*(int(v) if v else None for v in parts))

    return tuple(one(t.strip()) for t in s.split(",")) if s else ()


def disk_value(folder, name, index=()):
    from safetensors import safe_open

    for shard in sorted(Path(folder).glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as f:
            if name in f.keys():
                return f.get_slice(name)[index].clone() if index else f.get_tensor(name).clone()
    raise KeyError(name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--name")
    p.add_argument("--index", default="")
    p.add_argument("--source", choices=["disk", "full", "text"], default="disk")
    p.add_argument("--save", help="destination safetensors file for exact retrieved values")
    a = p.parse_args()
    idx = parse_index(a.index)
    if a.source == "disk":
        if not a.name:
            p.error("provide a checkpoint tensor name")
        x = disk_value(a.folder, a.name, idx)
    else:
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

        cls = AutoModelForImageTextToText if a.source == "full" else AutoModelForCausalLM
        op = Inspection(
            cls.from_pretrained(a.folder, local_files_only=True, dtype="auto").eval()
        )
        if not a.name:
            print(json.dumps(op.inventory(), indent=2))
            return
        x = op.tensor(a.name, idx)
    print(json.dumps(info(x)))
    if a.save:
        from safetensors.torch import save_file

        dest = Path(a.save).resolve()
        src = Path(a.folder).resolve()
        if dest.exists() or dest.is_relative_to(src):
            raise ValueError("Use a new file outside the model directory")
        save_file({a.name: x.contiguous()}, str(dest))
    elif x.numel() <= 2048:
        print(x.tolist())
    else:
        p.error("supply --save for more than 2048 values")


if __name__ == "__main__":
    main()


class Hodoscope(Inspection):
    """Inspect on demand, then pass selected time-by-channel arrays to the bundled field engine."""

    def field(self, signals, seed=0, n_pair=64):
        from .field import relational_field

        if not signals:
            raise ValueError("select time-by-channel signals first")
        a = {
            k: v.detach().float().cpu().numpy() if isinstance(v, torch.Tensor) else v
            for k, v in signals.items()
        }
        return relational_field(a, seed=seed, n_pair=n_pair)

    def operations(self, *args, **kwargs):
        from .operations import operations

        return operations(self, *args, **kwargs)

    @staticmethod
    def paired_diastema(before, after):
        """For synchronized replays use one pooled standardization and quantile grid.
        Offline comparison only. Both runs define the grid. This is not a causal trigger.
        """
        import numpy as np

        from .field import diastema_matrix, field_distributions

        if not before or set(before) != set(after):
            raise ValueError("named sites differ or empty")

        def cast(t):
            return (
                t.detach().float().cpu().numpy()
                if isinstance(t, torch.Tensor)
                else np.asarray(t)
            )

        joined = {}
        n = len(next(iter(before.values())))
        if n == 0:
            raise ValueError("empty time axis")
        for key in before:
            x, y = cast(before[key]), cast(after[key])
            if x.shape != y.shape or len(x) != n:
                raise ValueError("aligned windows required")
            joined[key] = np.concatenate([x, y], axis=0)
        taps, p = field_distributions(joined)
        return taps, diastema_matrix(p[:, :n]), diastema_matrix(p[:, n:])

    @staticmethod
    def cache_signals(cache, select=None):
        """Introspect Transformers cache layer state. Copies only requested numeric tensor slices.
        The schema is for dense dynamic/static keys, values, conv_states and recurrent_states.
        """
        select = {} if select is None else select
        records = {}
        values = {}
        for i, layer in enumerate(cache.layers):
            for key in ("keys", "values", "conv_states", "recurrent_states"):
                attr = getattr(layer, key, None)
                for name, t in walk(attr, f"layers.{i}.{key}"):
                    if not isinstance(t, torch.Tensor):
                        continue
                    records[name] = info(t)
                    if name in select:
                        values[name] = (
                            t.detach()[select[name]].to(device="cpu", copy=True).contiguous()
                        )
        if set(select) - set(values):
            raise KeyError(sorted(set(select) - set(values)))
        return records, values
