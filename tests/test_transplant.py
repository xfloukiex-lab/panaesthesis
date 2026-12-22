import unittest

import torch
from torch import nn

from hodos_monitor.access import instruments
from hodos_monitor.attach import attach
from hodos_monitor.blind import select
from hodos_monitor.bottleneck import redirect
from hodos_monitor.consensus import corroborate
from hodos_monitor.inverse import local_inverse
from hodos_monitor.repair import screen_gains
from hodos_monitor.transplant import kernel, transplant


def net(sign=1.0):
    m = nn.Sequential(
        nn.Linear(2, 4, bias=False), nn.ReLU(), nn.Linear(4, 2, bias=False)
    ).eval()
    m[0].weight.data.copy_(torch.cat((torch.eye(2), -torch.eye(2))))
    m[2].weight.data.copy_(torch.tensor([[1.0, sign, -1.0, -sign], [1.0, 1.0, 1.0, 1.0]]))
    return m


class TestTransfer(unittest.TestCase):
    def test_kernel(self):
        a = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]])
        self.assertTrue(
            torch.allclose(kernel(a, a), torch.diag(torch.tensor([0.5, 0.5, 0.0]).double()))
        )

    def test_mapping(self):
        d = net(-1.0)
        r = net()
        x = torch.randn(50, 2)
        s, k, _ = instruments(r)
        z = r(x)
        e, ab, _ = transplant(d, r, ["0"], ["0"], "2", "2")
        with k.apply(e):
            self.assertTrue(torch.allclose(r(x), d(x)))
        with attach(s, "2", *ab):
            self.assertTrue(torch.allclose(r(x), d(x), atol=1e-6))
        self.assertTrue(torch.equal(z, r(x)))
        with self.assertRaises(ValueError):
            transplant(d.train(), r, ["0"], ["0"], "2", "2")

    def test_witness(self):
        self.assertIsNone(corroborate(net(), net(-1.0), net(), ["0"], "2")[0])
        self.assertIsNotNone(corroborate(net(), net(), net(-1.0), ["0"], "2")[0])

    def test_bottleneck(self):
        r = nn.Sequential(
            nn.Linear(2, 1, bias=False),
            nn.Linear(1, 2, bias=False),
            nn.ReLU(),
            nn.Linear(2, 1, bias=False),
        ).eval()
        r[1].weight.data.copy_(torch.tensor([[1.0], [-1.0]]))
        r[3].weight.data.copy_(torch.tensor([[1.0, -1.0]]))
        e, _ = redirect(net(-1.0), r, ["0"], ["0", "1"], "2", "3")
        self.assertTrue(torch.allclose(e.value, torch.tensor([[1.0, -1.0]])))

    def test_gains(self):
        m = nn.Sequential(nn.Linear(2, 2, bias=False)).eval()
        m[0].weight.data.copy_(-torch.eye(2))
        e, _ = screen_gains(m, ["0"], lambda n: m(torch.eye(2).repeat(n, 1)), torch.arange(2))
        self.assertTrue(torch.equal(e.value, torch.eye(2)))
        with self.assertRaises(ValueError):
            screen_gains(m, ["0"], lambda n: m(torch.eye(2)), torch.arange(2))
        self.assertFalse(m[0]._forward_hooks)

    def test_inverse(self):
        m = nn.Sequential(nn.Linear(2, 2, bias=False)).eval()
        m[0].weight.data.copy_(torch.eye(2))
        x = torch.eye(2)
        y = x.clone()
        y[0, 0] = 0.34
        e, _ = local_inverse(m, (x, y), (x, y))
        self.assertTrue(torch.allclose(e["0.weight"], y))
        with self.assertRaises(ValueError):
            local_inverse(m, (x, y), (x, y), max_elements=1)
        self.assertTrue(torch.equal(m(x), x))

    def test_bank(self):
        m = nn.Sequential(nn.Linear(2, 2, bias=False)).eval()
        x = torch.eye(2)
        m[0].weight.data.copy_(x)
        self.assertFalse(select(m, (x, x), (x, x))[0])
        m[0].weight.data[0] *= -1
        self.assertTrue(torch.equal(select(m, (x, x), (x, x))[0]["0.weight"], x))
        self.assertEqual(float(m[0].weight[0, 0].detach()), -1.0)
