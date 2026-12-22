"""Optional eager PyTorch operator probe for Hodoscope. Uses torch dispatch in the current thread.
It exposes torch operation *boundaries*, not the arithmetic inside a single kernel.
"""

from collections import defaultdict
from contextlib import contextmanager

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .inspect_model import info, walk


class _Probe(TorchDispatchMode):
    def __init__(self, select, match, limit):
        super().__init__()
        self.stack = []
        self.select = select
        self.match = match
        self.limit = limit
        self.rows = []
        self.values = {}
        self.calls = defaultdict(int)
        self.truncated = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        op = str(func)
        if not self.stack or not self.match(op):
            return func(*args, **kwargs)
        name = self.stack[-1]
        j = self.calls[name, op]
        self.calls[name, op] += 1

        def snapshot(obj, prefix):
            for leaf, t in walk(obj, prefix):
                if not isinstance(t, torch.Tensor):
                    continue
                key = (name, op, j, leaf)
                if len(self.rows) < self.limit:
                    self.rows.append(dict(module=name, op=op, call=j, signal=leaf, **info(t)))
                else:
                    self.truncated = True
                if key in self.select:
                    self.values[key] = (
                        t.detach()[self.select[key]].to(device="cpu", copy=True).contiguous()
                    )

        snapshot(args, "in")
        snapshot(kwargs, "kw")
        y = func(*args, **kwargs)
        snapshot(y, "out")
        return y


@contextmanager
def operations(scope, modules, select=None, match=lambda op: True, limit=20000):
    """Scopes include computations of unlisted descendants. List child modules for more precision."""
    probe = _Probe(select or {}, match, limit)
    handles = []
    try:
        for n in modules:
            m = scope.modules[n]

            def before(m, x, n=n):
                probe.stack.append(n)

            def after(m, x, y):
                probe.stack.pop()

            handles.append(m.register_forward_pre_hook(before))
            handles.append(m.register_forward_hook(after, always_call=True))
        with probe:
            yield probe
    finally:
        for handle in handles:
            handle.remove()
