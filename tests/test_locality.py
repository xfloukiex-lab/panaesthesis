import unittest

import torch

from hodos_monitor.access import instruments, parameter
from hodos_monitor.keyed import interpolate
from hodos_monitor.locality import exposure, protect_sequence


class Locality(unittest.TestCase):
    def test_prefix_leak(self):
        model = torch.nn.Sequential(torch.nn.Linear(3, 2))
        scope, _, _ = instruments(model)
        site = parameter("0.weight")
        x = torch.tensor([1.0, 1.0, 0.0])
        delta = torch.ones(2)
        keys = torch.eye(3)[[1, 0, 2]].unsqueeze(0)
        mask = torch.tensor([[False, True, True]])
        endpoint = interpolate(scope, site, x, delta, keys[:, -1])
        audit = exposure(endpoint, keys, mask)
        self.assertEqual(audit["peak"].item(), 0.5)
        self.assertEqual(audit["position"].item(), 1)
        full = protect_sequence(scope, site, x, delta, keys, mask)
        self.assertEqual(exposure(full, keys, mask)["peak"].item(), 0)
        self.assertTrue(torch.equal((full.B @ full.A) @ x, delta))
        with self.assertRaises(ValueError):
            protect_sequence(scope, site, x, delta, keys, ~(mask & False))
        with self.assertRaises(ValueError):
            exposure(full, keys, mask & False)
        with self.assertRaises(ValueError):
            exposure(full, keys, mask.float())
