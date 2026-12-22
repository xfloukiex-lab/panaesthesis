"""Check error paths and resource cleanup for PyTorch instruments."""

import unittest

import torch

from hodos_monitor.access import instruments
from hodos_monitor.adapters import TorchModuleAdapter
from hodos_monitor.attach import attach, attach_rows
from hodos_monitor.trials import change_rows


class HookSafety(unittest.TestCase):
    def test_adapter_preserves_other_hooks(self):
        net = torch.nn.Sequential(torch.nn.Linear(2, 2)).eval()
        owner = net[0].register_forward_hook(lambda *args: None)
        self.addCleanup(owner.remove)
        before = list(net[0]._forward_hooks)
        adapter = TorchModuleAdapter(net)
        self.assertGreater(len(net[0]._forward_hooks), len(before))
        adapter.close()
        adapter.close()
        self.assertEqual(list(net[0]._forward_hooks), before)

    def test_attachment_failure_removes_hook(self):
        net = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False)).half().eval()
        scope, _, _ = instruments(net)
        x = torch.ones(2, 1, dtype=torch.float16)
        y = net(x)
        a = torch.ones(1, 1)
        for active in (
            attach(scope, "0", a, a, 1e6),
            attach_rows(scope, "0", [([0], a, a, 1e6)]),
        ):
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                with active:
                    net(x)
            self.assertTrue(torch.equal(net(x), y))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            with attach(scope, "0", a, a, float("nan")):
                self.fail()

    def test_row_substitution_after_cast(self):
        net = torch.nn.Sequential(torch.nn.Identity()).eval()
        x = torch.ones(1, 2, 1, dtype=torch.float16)
        _, knife, _ = instruments(net)
        with self.assertRaisesRegex(ValueError, "overflow"):
            with change_rows(knife, "0", {0: lambda v: torch.tensor([1e6])}):
                net(x)
        self.assertTrue(torch.equal(net(x), x))
