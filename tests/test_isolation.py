import sys
import unittest
from types import SimpleNamespace as NS

import torch


class TestIsolation(unittest.TestCase):
    def test_isolated(self):
        import subprocess

        p = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import sys,torch
class NoMeasurements:
 def find_spec(self,name,*args):
  if name in ['hodos_monitor.equations','hodos_monitor.field','hodos_monitor.family']:
   raise ImportError(name)
sys.meta_path.insert(0,NoMeasurements())
from hodos_monitor.access import instruments,Site,parameter
from hodos_monitor.keyed import interpolate
from hodos_monitor.attach import attach
m=torch.nn.Sequential(torch.nn.Linear(3,2,bias=False))
with torch.no_grad():m[0].weight.copy_(torch.tensor([[1.,2.,3.],[4.,5.,6.]]))
s,k,g=instruments(m);p=parameter('0.weight');a=Site('0',(0,),'in.0');b=Site('0',(0,))
x=torch.tensor([[0.,1.,1.],[1.,0.,0.]])
w=s.read(p)
with s.observe(dict(key=a,result=b)) as obs:y=m(x)
assert torch.equal(w@obs['key'][0],obs['result'][0])
r=interpolate(s,p,x[0],-y[0]*.5,x[1:])
with k.apply(r.edit(s)):z=m(x)
assert torch.equal(z[0],.5*y[0]) and torch.equal(z[1],y[1]) and torch.equal(w,s.read(p))
with attach(s,'0',r.A,r.B):assert torch.equal(m(x),z)
with k.cut(b):assert m(x)[0].count_nonzero()==0
with g.block(a,b,lambda v:v[-1].item()>0) as ev:
 assert m(x)[0].count_nonzero()==0
 assert torch.equal(m(x.flip(0)),y.flip(0))
assert [e['fired'] for e in ev]==[True,False] and torch.equal(m(x),y)
assert not set(['hodos_monitor.field','hodos_monitor.equations','hodos_monitor.family'])&sys.modules.keys()
try:interpolate(s,p,x[0],-y[0],x)
except ValueError:pass
else:raise AssertionError
""",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_linear_offset(self):
        from hodos_monitor.trials import branches

        d = dict(
            ids=[[1, 0]],
            mask=torch.ones(1, 2, dtype=torch.long),
            pre=[[0]],
            seen=torch.tensor([[True, False]]),
            draws=torch.tensor([[0.4]]),
            layers=[dict(cumulative_length_linear=torch.tensor(1))],
        )

        def factory():
            return NS(layers=[NS()])

        branches(d, factory, 2)
        d["layers"][0]["cumulative_length_linear"] -= 1
        with self.assertRaises(ValueError):
            branches(d, factory, 2)

    def test_exchange(self):
        from hodos_monitor.access import Site, instruments

        s, k, g = instruments(torch.nn.Sequential(torch.nn.Identity()))
        t = torch.arange(6).view(2, 3)
        base = t.clone()
        cache = NS(layers=[NS(recurrent_states={0: t})])
        p = next(iter(s.cache_sites(cache, "")))
        q = Site("0", (0,), p.signal)
        self.assertTrue(torch.equal(s.cache_read(cache, q), base[0]))
        with g.cache_block(cache, q, lambda x: True):
            self.assertEqual(t[0].count_nonzero(), 0)
        with g.cache_block(cache, q, lambda x: False):
            self.assertTrue(torch.equal(base, t))
        with self.assertRaises(RuntimeError):
            with k.cache_replace(cache, q, 10):
                raise RuntimeError()
        self.assertTrue(torch.equal(t, base))
        self.assertEqual(k.transplant(cache, [p], {0: 1, 1: 0}), [6])
        self.assertTrue(torch.equal(t, base.flip(0)))
        with self.assertRaises(IndexError):
            k.transplant(cache, [p], {1: 2})

    def test_abstention(self):
        from hodos_monitor.diagnosis import (
            decide,
            difference,
            duplicate_rate,
            recurrent_suffix,
        )

        self.assertFalse(decide(0.8, 0.8))
        self.assertFalse(decide(float("nan"), 0.2))
        self.assertTrue(decide(0.8, 0.3))
        self.assertFalse(recurrent_suffix([1] * 7, 4))
        self.assertTrue(recurrent_suffix([1] * 8, 4))
        self.assertEqual(duplicate_rate([1] * 7, 4), 0)
        self.assertGreater(difference([[0.0, 0.0]], [[1.0, 1.0]]).score([[2.0, 1.0]])[0], 0)
