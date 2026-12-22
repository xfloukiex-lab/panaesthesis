import unittest
from types import SimpleNamespace

import torch

from hodos_monitor.access import Site, instruments
from hodos_monitor.routes import edit_fork, route


class Routes(unittest.TestCase):
    def test_edge(self):
        m = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Identity())
        s, k, g = instruments(m)
        x = torch.arange(12).reshape(3, 4)
        with route(k, Site("1", (1,), "in.0"), {0: 1, 1: 0}) as events:
            with s.observe({"source": Site("0"), "target": Site("1", (), "in.0")}) as v:
                y = m(x)
        self.assertTrue(torch.equal(x, v["source"][0]) and torch.equal(y, v["target"][0]))
        self.assertEqual(events, [2])
        self.assertEqual(y[:, 1].tolist(), [5, 1, 9])
        with self.assertRaises(IndexError):
            with route(k, Site("1"), {0: 5}):
                m(x)
        self.assertTrue(torch.equal(x, m(x)) and not m[1]._forward_hooks)

    def test_atomic(self):
        m = torch.nn.Sequential(torch.nn.Identity())
        s, k, g = instruments(m)
        a = torch.ones(2, 3, dtype=torch.float16)
        b = a.clone()
        c = SimpleNamespace(layers=[SimpleNamespace(keys=a, values=b)])
        x = Site("0", (0,), "cache.keys")
        y = Site("0", (1,), "cache.values")
        z = [(x, torch.zeros_like)]
        with self.assertRaises(ValueError):
            edit_fork(k, c, z)
        with self.assertRaises(ValueError):
            edit_fork(k, c, z + [(y, lambda t: t.float() * 1e8)], disposable=True)
        self.assertTrue(torch.equal(a, b))
        with self.assertRaises(ValueError):
            edit_fork(k, c, z + z, disposable=True)
        self.assertEqual(edit_fork(k, c, z, disposable=True), [3])
        self.assertEqual(a.sum(), 3)
