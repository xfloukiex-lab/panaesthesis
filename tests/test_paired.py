import unittest

import torch

from hodos_monitor.access import instruments, parameter
from hodos_monitor.keyed import interpolate
from hodos_monitor.paired import compare_linear


class Paired(unittest.TestCase):
    def test_computation(self):
        m = torch.nn.Sequential(torch.nn.Linear(3, 4, bias=False))
        with torch.no_grad():
            m[0].weight.fill_(1.0)
        x = torch.ones(5, 1, 3)
        s, k, _ = instruments(m)
        p = parameter("0.weight")
        r = interpolate(s, p, x[0, 0], torch.full((4,), -1.5))
        with compare_linear(k, p, [([0], None), ([1], r.edit(s)), ([3], r)]) as proof:
            self.assertTrue(torch.equal(m(x)[:, 0, 0], torch.tensor([3.0, 1.5, 3.0, 1.5, 3.0])))
        self.assertEqual(proof["calls"], 1)
        with self.assertRaises(ValueError):
            with compare_linear(k, p, [([2], None), ([2], r)]):
                pass
        with self.assertRaises(IndexError):
            with compare_linear(k, p, [([9], r)]):
                m(x)
        self.assertTrue(torch.all(m(x) == 3) and not m[0]._forward_hooks)
