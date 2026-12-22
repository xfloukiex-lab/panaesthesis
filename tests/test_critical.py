import subprocess
import sys
import unittest

import torch
from torch import nn

from hodos_monitor.access import Site, instruments, parameter
from hodos_monitor.alignment import dense_graft, observe_once, ridge_map
from hodos_monitor.attach import attach
from hodos_monitor.channel_diagnosis import capture, rescale, resolve, search, witness
from hodos_monitor.coupled import apply_all
from hodos_monitor.subspace_transfer import project_rays


class Operator(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(713)

    def test_weight_overflow(self):
        m = nn.Sequential(nn.Linear(3, 2)).half().eval()
        s, k, _ = instruments(m)
        a = parameter("0.weight")
        orig = s.read(a)
        with self.assertRaises(ValueError):
            with k.replace(a, torch.full((2, 3), 1.0e6)):
                self.fail("write allowed")
        self.assertTrue(torch.equal(orig, s.read(a)))
        with self.assertRaises(ValueError):
            with k.replace(Site("0"), torch.full((3, 2), 1.0e6)):
                m(torch.ones(3, 3).half())
        self.assertFalse(m[0]._forward_hooks)

    def test_per_row_and_failure_cleanup(self):
        m = nn.Sequential(nn.Identity()).eval()
        s, k, g = instruments(m)
        x = torch.arange(12).view(4, 3).float()

        def policy(z):
            v = z[:, 0] > 4
            z.fill_(-4)
            return v[:, None] & (torch.arange(3) == 2)

        with g.block_where(Site("0"), policy, logits=True) as log:
            y = m(x)
            self.assertTrue(torch.equal(x[:2], y[:2]))
            self.assertTrue(y[2:, -1].isneginf().all())
            self.assertTrue(torch.equal(m(x.flip(0)), y.flip(0)))
            self.assertTrue(torch.equal(m(x[:1]), x[:1]))
        self.assertEqual([e["blocked"] for e in log], [2, 2, 0])
        self.assertTrue(torch.equal(x, torch.arange(12).view(4, 3)))
        for pred in [
            lambda v: v > -1,
            lambda v: torch.ones(len(v), 1, dtype=torch.bool),
            lambda v: v,
        ]:
            with self.assertRaises(ValueError):
                with g.block_where(Site("0"), pred, logits=True):
                    m(x)
            self.assertFalse(m[0]._forward_hooks)
        with g.block_where(Site("0", (slice(None), 1)), lambda x: x > 5):
            self.assertEqual(m(x)[:, 1].tolist(), [1, 4, 0, 0])

    def test_alignment(self):
        a = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 1)).double().eval()
        b = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1)).double().eval()
        x = torch.randn(64, 2, dtype=torch.double)
        z = x @ torch.randn(2, 3, dtype=x.dtype) + 2
        fit = ridge_map(x, z, 1e-8)
        edits = dense_graft(a, b, ["0", "2"], ["0", "2"], fit)
        pre = b(x)
        s, k, g = instruments(b)
        with apply_all(k, edits):
            self.assertTrue(torch.allclose(b(x), a(z), atol=1e-7))
        self.assertTrue(torch.equal(b(x), pre))
        with self.assertRaises(ValueError):
            ridge_map(x * 0, z)
        with self.assertRaises(ValueError):
            observe_once(b, Site("1"), lambda: (b(x), b(x)))
        self.assertFalse(b[1]._forward_hooks)
        b.add_module("alias", b[2])
        with self.assertRaises(ValueError):
            dense_graft(a, b, ["0", "2"], ["0", "2"], fit)

    def test_ambiguous_physical_repair(self):
        m = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 3)).double().eval()
        x = torch.randn(80, 4, dtype=torch.double)
        y, h = capture(m, x)
        s, k, g = instruments(m)
        with apply_all(k, rescale(m, "1", 2, 4.0, "incoming")):
            p, _ = search(m, x, y)
            self.assertEqual(p["unit"], 2)
            self.assertAlmostEqual(p["gain"], 0.25, places=7)
            self.assertEqual(resolve(m, x, p)["verdict"], "ambiguous")
            self.assertEqual(resolve(m, x, p, witness(h))["side"], "incoming")
            with apply_all(k, rescale(m, "1", 2, 0.25, "outgoing")):
                alt, hidden = capture(m, x)
            self.assertTrue(torch.equal(y, alt))
            self.assertFalse(torch.equal(hidden["1"], h["1"]))
            self.assertEqual(resolve(m, x, p, witness(hidden))["side"], "outgoing")
        self.assertTrue(torch.equal(y, m(x)))
        self.assertIsNone(search(m, x, y)[0])
        with self.assertRaises(ValueError):
            rescale(m, "1", 2, -1.0, "incoming")

    def test_rectifier_transfer(self):
        def net():
            return nn.Sequential(
                nn.Linear(3, 8, bias=False),
                nn.Linear(8, 12, bias=False),
                nn.ReLU(),
                nn.Linear(12, 1, bias=False),
            ).eval()

        a, b = net(), net()
        x = torch.randn(80, 3)
        s, k, g = instruments(b)
        path = ["0", "1", "3"]
        with torch.no_grad():
            b[3].weight.copy_(a[3].weight.flip(1))
        p, (A, B), diag = project_rays(a, b, path, path)
        self.assertFalse(diag["dropped"])
        self.assertLessEqual(diag["full_rank"], 3)
        y = b(x)
        with k.apply(p):
            self.assertTrue(torch.allclose(b(x), a(x), atol=1.0e-5))
        with attach(s, "1", A, B):
            self.assertTrue(torch.allclose(b(x), a(x), atol=1.0e-5))
        self.assertTrue(torch.equal(b(x), y))
        with k.replace(parameter("0.weight", (slice(None), 1)), 0):
            with self.assertRaises(ValueError):
                project_rays(a, b, path, path)

    def test_all_measurements_unavailable(self):
        code = """
import sys,torch,importlib.abc
class Deny(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,*a):
  if fullname in {'hodos_monitor.field','hodos_monitor.equations','hodos_monitor.monitor','hodos_monitor.compare','hodos_monitor.portrait','hodos_monitor.weave'}:
   raise RuntimeError(fullname)
sys.meta_path.insert(0,Deny())
from hodos_monitor.access import instruments,Site,parameter
from hodos_monitor.channel_diagnosis import search,rescale
from hodos_monitor.coupled import apply_all
torch.manual_seed(4)
m=torch.nn.Sequential(torch.nn.Linear(3,6),torch.nn.ReLU(),torch.nn.Linear(6,2)).eval()
x=torch.randn(48,3);s,k,g=instruments(m)
site=parameter('0.weight',(2,));w=s.read(site)
with s.observe({'a':Site('0')}) as v:y=m(x)
assert torch.allclose(v['a'][0][:,2],x@w+m[0].bias[2],atol=1.e-6)
with k.cut(Site('1')):assert torch.equal(m(x),m[2].bias.expand(48,-1))
with g.block(Site('0'),Site('1'),lambda a:bool(a.max()>0)):assert torch.equal(m(x),m[2].bias.expand(48,-1))
with g.block(Site('0'),Site('1'),lambda a:bool(a.max()<0)):assert torch.equal(m(x),y)
with apply_all(k,rescale(m,'1',2,2,'incoming')):
 p,_=search(m,x,y)
 with apply_all(k,rescale(m,p['node'],p['unit'],p['gain'],'incoming')):assert torch.allclose(m(x),y,atol=1.e-5)
assert torch.equal(m(x),y) and torch.equal(s.read(site),w)
"""
        subprocess.run([sys.executable, "-c", code], check=True)
