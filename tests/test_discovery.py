import unittest

import torch
from torch import nn

from hodos_monitor.access import Site, instruments, parameter
from hodos_monitor.coupled import apply_all
from hodos_monitor.discovery import Extended, Unsupported, discover, propose
from hodos_monitor.integrity import record, repair
from hodos_monitor.invariance import block_subspace, invariant_edit


class Reused(nn.Module):
    def __init__(self, conflict=False):
        super().__init__()
        self.stem = nn.Linear(3, 6, bias=False)
        self.relu = nn.ReLU()
        self.head = nn.Linear(6, 1, bias=False)
        self.conflict = conflict

    def forward(self, x):
        a = self.relu(self.stem(x))
        if self.conflict:
            self.relu(self.stem(x).clamp_min(0))
        else:
            self.relu(self.stem(x))
        return self.head(a)


class TestDiscovery(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)
        self.x = torch.randn(60, 3)
        self.m = nn.Sequential(
            nn.Linear(3, 6, bias=False),
            nn.Linear(6, 9, bias=False),
            nn.ReLU(),
            nn.Linear(9, 1, bias=False),
        ).eval()

    def test_duplicate(self):
        self.assertEqual(
            discover(Reused().eval(), self.x, 0)[0]["path"], ["stem", "relu", "head"]
        )
        with self.assertRaises(Unsupported):
            discover(Reused(True).eval(), self.x, 0)

    def test_install_and_gate(self):
        m, x = self.m, self.x
        z = m(x)
        d = Reused().eval()
        s, k, g = instruments(m)
        W = s.read(parameter("1.weight"))
        edits, b, info = propose(d, m, x)
        self.assertEqual(info["destination"]["path"], ["0", "1", "2", "3"])
        with apply_all(k, edits):
            with s.observe({"hidden": Site("2")}) as a:
                o = m(x)
            self.assertTrue(torch.equal(a["hidden"][0], m[:3](x)))
            self.assertTrue(torch.allclose(o, d(x), atol=1.0e-6))
            with k.cut(Site("2")):
                self.assertEqual(float(m(x).detach().abs().max()), 0.0)
            with g.block_where(Site("2"), lambda v: (x[:, 0:1] > 0).expand_as(v)):
                y = m(x)
                self.assertTrue(torch.equal(y[x[:, 0] <= 0], o[x[:, 0] <= 0]))
                self.assertFalse(y[x[:, 0] > 0].any())
            self.assertTrue(torch.equal(o, m(x)))
        self.assertTrue(torch.equal(s.read(parameter("1.weight")), W))
        self.assertTrue(torch.equal(z, m(x)))
        self.assertTrue(torch.equal(Extended(m, b)(x)[:, :1], z))

    def test_integrity(self):
        m = self.m
        x = self.x
        r = record(m)
        before = m(x)
        self.assertEqual(repair(m, r), [])
        with torch.no_grad():
            m[0].weight[2:4].zero_()
            m[1].weight[:, 1].zero_()
        z = m(x)
        edits = repair(m, r)
        self.assertEqual(len(edits), 2)
        with apply_all(instruments(m)[1], edits):
            self.assertTrue(torch.equal(before, m(x)))
        self.assertTrue(torch.equal(z, m(x)))
        with torch.no_grad():
            m[0].weight[4].zero_()
        with self.assertRaises(Unsupported):
            repair(m, r)
        with self.assertRaises(Unsupported):
            repair(m, {})

    def test_paired(self):
        x = self.x
        m = self.m
        y = x.clone()
        y[:, 1] += 4
        edits, V, _ = invariant_edit(m, x, y, limit=1)
        self.assertEqual(len(edits), 1)
        with self.assertRaises(Unsupported):
            invariant_edit(m, x, x.roll(1, 0), limit=1)
        s, k, g = instruments(m)
        z = m(x)
        with block_subspace(g, Site("0", (), "in.0"), V, lambda a: a[:, 0] > 0):
            a = m(x)
            self.assertTrue(torch.equal(a[x[:, 0] <= 0], z[x[:, 0] <= 0]))
            self.assertTrue(torch.allclose(a[x[:, 0] > 0], m(y)[x[:, 0] > 0], atol=1.0e-6))
        self.assertTrue(torch.equal(z, m(x)))
        with self.assertRaises(Unsupported):
            with block_subspace(g, Site("0", (), "in.0"), V, lambda a: True):
                m(x)
        self.assertTrue(torch.equal(z, m(x)))

    def test_protected(self):
        x = self.x
        t = x.clone()
        t[:, 1] += 3
        m = nn.Sequential(nn.Linear(3, 6), nn.ReLU(), nn.Linear(6, 4)).eval()
        z = m(x)
        with self.assertRaisesRegex(Unsupported, "shared protected"):
            invariant_edit(m, x, t, columns=[0, 1])
        self.assertTrue(torch.equal(m(x), z))
        with self.assertRaises(Unsupported):
            invariant_edit(m, x, t, columns=[0, 0])

    def test_contract(self):
        from hodos_monitor.invariance import calibrated_gain

        x = self.x
        y = x.clone()
        y[:, 0] += 1
        m = self.m
        base = m(x)
        with self.assertRaises(Unsupported):
            calibrated_gain(m, x, y, x * 2, [0])
        p, a, v = calibrated_gain(m, x, y, x * 2, [0], gain_invariant=True)
        self.assertAlmostEqual(a, 0.5)
        with apply_all(instruments(m)[1], p["scale"]):
            self.assertTrue(torch.allclose(m(x * 2), base))
        self.assertTrue(torch.equal(m(x), base))

    def test_consistency(self):
        from hodos_monitor.access import Edit
        from hodos_monitor.invariance import consistency_gate

        x = self.x
        m = nn.Sequential(nn.Linear(3, 3, bias=False)).eval()
        a = m(x)
        w = m[0].weight.detach().clone()
        n = parameter("0.weight")

        def plan(z):
            return [Edit(n, z)]

        self.assertFalse(consistency_gate(m, plan(w), x, [0, 1])[0])
        v = w.clone()
        v[:2] *= -1
        self.assertTrue(consistency_gate(m, plan(v), x, [0, 1])[1].all())
        with self.assertRaises(Unsupported):
            consistency_gate(m, plan(-w), x, [0, 1])
        self.assertTrue(torch.equal(a, m(x)))

    def test_views(self):
        from hodos_monitor.invariance import unanimous_views

        v = torch.tensor([0, 0, 1])
        p = torch.tensor([1, 1, 1])
        self.assertEqual(
            unanimous_views(v, p, torch.tensor([[1, 1], [0, 1], [1, 1]])).tolist(),
            [True, False, False],
        )
        with self.assertRaises(Unsupported):
            unanimous_views(v, p, torch.empty(3, 0, dtype=torch.long))
