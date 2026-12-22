import itertools
import unittest

import numpy as np
import torch
from torch import nn

from hodos_monitor import challenge, landmark, permission
from hodos_monitor import detour as d
from hodos_monitor.access import Site, instruments, parameter
from hodos_monitor.conditional import block_adapter


class Net(nn.Module):
    def __init__(self, n=2, donor=False):
        super().__init__()
        self.hidden = nn.Linear(n, n * 2, bias=False)
        self.head = nn.Linear(n * 2, 2, bias=False)
        w = (
            torch.eye(n)
            if n == 2
            else torch.tensor([[1, -1, 0], [0, 0, 1]] if donor else [[1, 1, 0], [1, 0, 0]])
        )
        with torch.no_grad():
            self.hidden.weight.copy_(torch.cat((torch.eye(n), -torch.eye(n))))
            self.head.weight.copy_(torch.cat((w, -w), 1))

    def forward(self, x):
        return self.head(self.hidden(x).relu())


def graph():
    return {e: Net().eval() for e in itertools.permutations(range(5), 2)}


def maps(g):
    return {e: d.matrices(m, ["hidden", "head"]) for e, m in g.items()}


class TestConditionalTransfer(unittest.TestCase):
    def test_no_equations(self):
        g = graph()
        m = g[0, 1]
        s, k, h = instruments(m)
        x = torch.tensor([[1.0, -2.0]])
        site = parameter("head.weight")
        with k.replace(site, -s.read(site)):
            a = maps(g)
            res = d.locate(a)
            self.assertEqual([e for e, v in res.items() if v["flag"]], [(0, 1)])
            plan = d.propose(a, (0, 1), res[0, 1])
            self.assertTrue(plan["allowed"])
            with k.apply(plan["edit"]):
                with s.observe({"h": Site("head", (), "in.0"), "w": site}) as tr:
                    y = m(x)
                torch.testing.assert_close(y, x)
                torch.testing.assert_close(y, tr["h"][0] @ tr["w"][0].T)
                with h.block(
                    Site("hidden", (0, 0)), Site("head", (0, 0)), lambda v: v > 0
                ) as log:
                    self.assertEqual(m(x)[0, 0], 0)
                    self.assertTrue(torch.equal(m(-x), -y))
                    self.assertEqual([z["fired"] for z in log], [True, False])
            self.assertTrue(torch.equal(m(x), -x))
        self.assertTrue(torch.equal(m(x), x))
        with self.assertRaises(ValueError):
            d.locate({(0, 1): a[0, 1]})

    def test_frame(self):
        g = graph()
        v = np.tile(np.eye(2), (5, 1, 1))
        with landmark.reframe(g, 3, np.array([[0.0, 1.0], [1.0, 0.0]]), "hidden"):
            a = maps(g)
            self.assertFalse(any(r["flag"] for r in d.locate(a).values()))
            self.assertIsNone(landmark.align(a, v[:, [0, 0]]))
            i, q = landmark.align(a, v)
            self.assertEqual(i, 3)
            with self.assertRaisesRegex(RuntimeError, "rollback"):
                with landmark.reframe(g, i, q, "hidden"):
                    for m in g.values():
                        torch.testing.assert_close(m(torch.eye(2)), torch.eye(2))
                    raise RuntimeError("rollback")
            for e, w in maps(g).items():
                for j, k in zip(w, a[e]):
                    np.testing.assert_array_equal(j, k)

    def test_choice(self):
        m = Net(3).eval()
        n = Net(3, True).eval()
        t = torch.tensor([[0.2, 0.5], [0.8, -0.34], [0.6, -0.88]])
        old = m.head.weight.detach().clone()
        w, log = permission.propose(m, n, t, t.flip(0))
        self.assertEqual(permission.choose(w, log), "permission")
        self.assertTrue(
            torch.equal(w["permission"][0], old[0]) and torch.equal(m.head.weight, old)
        )
        with self.assertRaises(ValueError):
            permission.propose(m, n, -t, t)

    def test_pair(self):
        y = torch.tensor([[1.0, 0.0, 7.0], [1.0, 9.0, 6.0]])
        self.assertEqual(challenge.pair(y), [1, 2])
        self.assertIsNone(
            challenge.veto(y[:, [1, 2]], torch.tensor([0.0, 4.0]), 0.05, [True] * 2)
        )
        with self.assertRaises(ValueError):
            challenge.disagreement(y * float("nan"))

    def test_guard_mixed_rows_and_cleanup(self):
        m = Net().eval()
        s = instruments(m)[0]
        x = torch.tensor([[1.0, 0.0], [-2.0, 0.0]])
        a = torch.ones(1, 4)
        b = torch.ones(2, 1)
        with block_adapter(s, "head", a, b, lambda v: v[:, 0] > 0):
            y = m(x)
            self.assertTrue(torch.equal(y[0], x[0]))
            self.assertTrue(torch.equal(m(x.flip(0)), y.flip(0)))
            self.assertFalse(torch.equal(y[1], x[1]))
        with self.assertRaises(ValueError):
            with block_adapter(s, "head", a, b, lambda v: v > 0):
                m(x)
        self.assertTrue(torch.equal(m(x), x))

    def test_knots(self):
        w = maps(graph())[0, 1]
        np.testing.assert_allclose(d.knots([w]), np.arange(9) / 2)
        with self.assertRaises(ValueError):
            d.knots([w], 5)
