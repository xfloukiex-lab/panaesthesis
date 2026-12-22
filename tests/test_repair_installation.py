import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from hodos_monitor.access import instruments
from hodos_monitor.autorepair import diagnose, predict_affected
from hodos_monitor.completion import direction, readout
from hodos_monitor.install import certify, propose
from hodos_monitor.phase import phase_readout


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(8, 8)
        self.out = nn.Linear(8, 8, bias=False)
        self.out.weight = self.token.weight
        with torch.no_grad():
            self.out.weight.copy_(torch.eye(8))

    def forward(self, input_ids):
        return self.out(self.token(input_ids))


class TestRepairInstallation(unittest.TestCase):
    def setUp(self):
        self.a = nn.Sequential(nn.Linear(3, 2, bias=False)).double().eval()
        with torch.no_grad():
            self.a[0].weight.copy_(torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, -1.0]]))
        x = torch.randn(
            (80, 3), dtype=torch.double, generator=torch.Generator().manual_seed(509)
        )
        y = self.a(x).detach()
        self.raw = dict(x=x[:24], y=y[:24], check=x[24:40], expected=y[24:40])
        self.hold = (x[40:], y[40:])

    def test_protect_and_veto(self):
        self.assertEqual(diagnose(self.a, **self.raw).status, "unchanged")
        self.raw["expected"][0, 1] += 1
        self.assertEqual(diagnose(self.a, **self.raw).status, "abstain")

    def test_install_reload_and_refuse_overwrite(self):
        with torch.no_grad():
            self.a[0].weight[1, 2] = 1.5
        initial = self.a[0].weight.clone()
        edits, _ = propose(self.a, self.raw)
        self.assertEqual(edits[0].site.index, (1, 2))
        self.assertTrue(predict_affected(self.a, edits[0], self.hold[0]).any())
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "new.pt"
            with self.assertRaises(ValueError):
                certify(self.a, edits, self.raw, (self.raw["x"], self.raw["y"]), p)
            r = certify(self.a, edits, self.raw, self.hold, p)
            self.assertEqual(r["status"], "installed")
            with self.assertRaises(FileExistsError):
                certify(self.a, edits, self.raw, self.hold, p)
            self.assertTrue(torch.equal(initial, self.a[0].weight))

    def test_pair_and_stale_validation(self):
        with torch.no_grad():
            self.a[0].weight[:, 0] += 3
        edits, _ = propose(self.a, self.raw)
        self.assertEqual(len(edits), 2)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "new.pt"
            self.hold[1][0] += 1
            self.assertEqual(
                certify(self.a, edits, self.raw, self.hold, p)["status"], "rejected"
            )
            self.assertFalse(p.exists())

    def test_incompatible(self):
        with self.assertRaises(ValueError):
            diagnose(self.a.train(), **self.raw)
        with self.assertRaises(ValueError):
            diagnose(self.a.eval(), **self.raw, max_weights=2)

    def test_mixed_phase_and_cleanup(self):
        m = Tiny().eval()
        s = instruments(m)[0]
        x = torch.tensor([[1, 2], [1, 3]])
        original = m(x)
        with phase_readout(s, "out", 1, 3, torch.ones(8)) as log:
            y = m(input_ids=x)
            self.assertEqual(y[0, -1, 3] - original[0, -1, 3], 1.0)
            self.assertTrue(torch.equal(y[1], original[1]))
            m(torch.tensor([[3], [2]]))
            self.assertEqual([z.tolist() for z in log], [[True, False], [False, False]])
            with self.assertRaises(ValueError):
                m(torch.tensor([[1]]))
        self.assertTrue(torch.equal(m(x), original))

    def test_tied(self):
        m = Tiny().eval()
        s = instruments(m)[0]
        x = torch.tensor([[3]])
        initial = m.token.weight.clone()
        with readout(s, "out", 3, torch.ones(8)):
            self.assertEqual(m(x)[0, 0, 3], 2)
            self.assertTrue(torch.equal(initial, m.token.weight))
        self.assertEqual(m(x)[0, 0, 3], 1)
        with self.assertRaises(ValueError):
            direction(initial[:1], initial[:1], initial[:1])
