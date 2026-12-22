import unittest

import torch

from hodos_monitor.access import Site, instruments
from hodos_monitor.response import hold_response


class Hold(unittest.TestCase):
    def test_control(self):
        m = torch.nn.Sequential(torch.nn.Identity())
        s, k, g = instruments(m)
        x = torch.tensor([[2.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
        with hold_response(k, Site("0"), [(0, 1, 2)], shift=1) as r:
            y = m(x)
            self.assertTrue(torch.equal(y[1], x[0]))
            self.assertEqual(y[2].tolist(), [0.0, 3.0, 0.0])
        self.assertEqual(r[0]["clamp"], r[0]["rotation"])
        for rows in [[(0, 1, 1)], [(0, 1, 2), (1, 3, 4)], [(0, 1, 4)]]:
            with self.assertRaises(ValueError):
                with hold_response(k, Site("0"), rows):
                    m(x)
        self.assertTrue(torch.equal(x, m(x)) and not m[0]._forward_hooks)

    def test_initial(self):
        from types import SimpleNamespace

        from hodos_monitor.response import verify_histories

        x = torch.ones(2, 1, dtype=torch.long)
        kw = dict(
            input_ids=x,
            attention_mask=x,
            position_ids=x - 1,
            draws=x.float() * 0.25,
            seen=x.bool(),
        )
        c = SimpleNamespace(layers=[])
        self.assertEqual(verify_histories(c, [0, 1], [[], []], **kw)["batched_fields"], 6)
        with self.assertRaises(ValueError):
            verify_histories(c, [0, 1], [[2], [3]], **kw)
