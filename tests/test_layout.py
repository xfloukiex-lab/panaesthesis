import unittest

import torch

from hodos_monitor.layout import layout, require_layout


class TestLayout(unittest.TestCase):
    def test_other_row(self):
        x = torch.arange(8).reshape(2, 4)
        m = torch.ones_like(x)
        a = layout(x, m, x, 8)
        require_layout(a, layout(x.clone(), m, x, 8))
        m[1, 0] = 0
        with self.assertRaisesRegex(ValueError, "mask"):
            require_layout(a, layout(x, m, x, 8))
        with self.assertRaises(ValueError):
            layout(x, m, x, 3)

    def test_empty_history(self):
        from hodos_monitor.layout import history_rows

        h = history_rows([[], [1], []], [0, 2])
        self.assertEqual(h.shape, (3, 0))
        self.assertEqual(h.dtype, torch.long)
        with self.assertRaises(ValueError):
            history_rows([[], [2]], [0, 1])
        with self.assertRaises(ValueError):
            history_rows([[1.5]], [0])
