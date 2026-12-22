"""CPU-only instrument contracts. Run in a new process with unittest discover."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch


class OperatorTests(unittest.TestCase):
    def test_optional_observer(self):
        blocked = dict.fromkeys(("hodos_monitor.field", "hodos_monitor.equations"))
        with patch.dict(sys.modules, blocked):
            from hodos_monitor.access import Site, instruments, parameter
            from hodos_monitor.attach import attach_rows
            from hodos_monitor.proposals import suppress_contribution
            from hodos_monitor.search_sites import _rank

            self.assertEqual(list(_rank([7, 7, 7])), [0.5] * 3)
            m = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False))
            w = m[0].weight
            with torch.no_grad():
                w.copy_(torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]]))
            s, k, g = instruments(m)
            x = torch.tensor([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
            before = m(x)
            base = w.clone()
            trigger = Site("0", (0, 2), "in.0")
            with s.observe(dict(live=trigger, weight=parameter("0.weight", (0, 2)))) as e:
                m(x)
            self.assertEqual(e["live"][0] * e["weight"][0], 6.0)
            p = suppress_contribution(s, "0", x[0])
            with self.assertRaises(ArithmeticError):
                with k.apply(p):
                    target = m(x)
                    self.assertFalse(torch.equal(before, target))
                    raise ArithmeticError()
            self.assertTrue(torch.equal(base, w))
            for dest in (p.site, Site("0", (slice(None), 2), "in.0")):
                with g.block(trigger, dest, lambda z: z > 1) as log:
                    self.assertTrue(torch.equal(m(x), target))
                    other = x * 0.5
                    self.assertTrue(torch.equal(m(other), before * 0.5))
                    self.assertEqual([v["fired"] for v in log], [True, False])
            with attach_rows(s, "0", [([1], torch.ones(1, 3), torch.ones(2, 1), 1)]):
                self.assertTrue(torch.equal(m(x), before + torch.tensor([[0.0], [3.0]])))
            self.assertTrue(torch.equal(before, m(x)))

    def test_alias(self):
        from hodos_monitor.access import instruments

        model = torch.nn.Module()
        model.left = model.right = torch.nn.Identity()
        s, _, _ = instruments(model)
        with s.watch(
            {(n, "out", 0): () for n in ("left", "right")}, modules=["left", "right"]
        ) as (_, v, _):
            model.right(torch.ones(2))
        self.assertEqual(set(v), {("left", "out", 0), ("right", "out", 0)})

    def test_replay(self):
        from hodos_monitor.trials import branches

        st = dict(
            ids=[[2, 1]],
            pre=[[1]],
            mask=torch.ones(1, 2, dtype=torch.long),
            seen=torch.tensor([[False, True, False]]),
            draws=torch.tensor([[0.7]]),
            layers=[
                dict(
                    keys=torch.ones(1, 1, 3), max_cache_len=3, cumulative_length=torch.tensor(1)
                )
            ],
        )

        def factory():
            return SimpleNamespace(layers=[SimpleNamespace(max_cache_len=3)])

        c, x, mask, pos, seen, u = branches(st, factory, 2)
        c.layers[0].keys[0].zero_()
        u[0].zero_()
        self.assertTrue(torch.equal(c.layers[0].keys[1], st["layers"][0]["keys"][0]))
        self.assertTrue(torch.equal(u[1], st["draws"][0]))
        for k, z in [
            ("mask", torch.zeros_like(st["mask"])),
            ("draws", torch.tensor([[1.0]])),
            ("pre", [[2]]),
        ]:
            with self.assertRaises(ValueError):
                branches({**st, k: z}, factory, 2)
        st["layers"][0]["cumulative_length"] = torch.tensor(0)
        with self.assertRaises(ValueError):
            branches(st, factory, 2)


class ArithmeticTests(unittest.TestCase):
    def test_groups(self):
        from hodos_monitor.access import instruments
        from hodos_monitor.experiment import switch_groups

        m = torch.nn.Sequential(torch.nn.Linear(2, 1, bias=False))
        m[0].weight.data.fill_(1.0)
        s, k, g = instruments(m)
        x = torch.ones(4, 1, 2)
        y = m(x)
        with switch_groups(k, "0", [([0, 1], None), ([2, 3], m[0].weight * 2)]) as report:
            z = m(x)
            self.assertTrue(torch.equal(z[:2], y[:2]) and torch.equal(z[2:], 2 * y[2:]))
        self.assertEqual(report["max_native_error"], 0.0)
        with self.assertRaises(ValueError):
            with switch_groups(k, "0", [([0], None), ([1, 2], None)]):
                pass
        hook = m[0].register_forward_hook(lambda mod, args, out: out + 1)
        try:
            with self.assertRaisesRegex(RuntimeError, "arithmetic drift"):
                with switch_groups(k, "0", [([1], None)]):
                    m(x)
        finally:
            hook.remove()
        self.assertTrue(torch.equal(m(x), y) and not m[0]._forward_hooks)


if __name__ == "__main__":
    unittest.main()
