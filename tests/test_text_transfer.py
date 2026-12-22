import tempfile
import unittest
from pathlib import Path

import torch

from hodos_monitor.access import Site, instruments, parameter
from hodos_monitor.transplant_text import (
    align_readout,
    apply,
    component,
    response,
    save,
)


class TestTextTransfer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(734)
        self.m = torch.nn.Sequential(
            torch.nn.Linear(4, 3, bias=False), torch.nn.Linear(3, 2, bias=False)
        ).eval()
        self.x = torch.randn(3, 2, 4)
        self.w = {"0": (torch.randn(1, 4), torch.randn(3, 1))}

    def test_component(self):
        a, b = self.w["0"]
        delta = b @ a
        (u, v), f = component(torch.zeros_like(delta), delta)
        self.assertTrue(torch.allclose(v @ u, delta, atol=2e-6))
        self.assertAlmostEqual(f, 1, 5)
        with self.assertRaises(ValueError):
            component(delta, delta)

    def test_derivative(self):
        m = self.m
        flags = [p.requires_grad for p in m.parameters()]
        z = m(self.x)
        G, margin = response(
            m, self.w, lambda: m(self.x)[:, -1], torch.tensor([1] * 3), torch.tensor([0] * 3)
        )
        with apply(m, self.w):
            y = m(self.x)[:, -1]
            self.assertTrue(torch.allclose(y[:, 1] - y[:, 0] - margin, G[0], atol=1e-5))
        self.assertTrue(torch.equal(z, m(self.x)))
        self.assertEqual(flags, [p.requires_grad for p in m.parameters()])

    def test_guard_and_access(self):
        # Raw scope, transient weights, then conditional blocking. No field scoring.
        m = self.m
        x = self.x
        s, k, g = instruments(m)
        addr = parameter("0.weight")
        old = s.read(addr)
        z = m(x)
        with s.observe({"w": addr, "v": Site("0")}) as v:
            m(x)
        self.assertTrue(torch.equal(v["v"][0], torch.nn.functional.linear(x, v["w"][0])))
        with k.cut(Site("0")):
            self.assertEqual(m(x).count_nonzero().item(), 0)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.safetensors"
            save(p, self.w)
            with self.assertRaises(FileExistsError):
                save(p, self.w)
            with self.assertRaisesRegex(RuntimeError, "abort"):
                with apply(m, p):
                    self.assertFalse(torch.equal(z, m(x)))
                    raise RuntimeError("abort")
        self.assertTrue(torch.equal(old, s.read(addr)) and torch.equal(z, m(x)))
        with g.block(Site("0", (), "in.0"), Site("0"), lambda v: v.sum() > 0) as events:
            a = x.abs()
            self.assertTrue(torch.equal(m(-a), m[1](-torch.nn.functional.linear(a, old))))
            self.assertEqual(m(a).count_nonzero().item(), 0)
            self.assertEqual([r["fired"] for r in events], [False, True])
        self.assertTrue(torch.equal(z, m(x)))

    def test_conflict(self):
        self.m.other = self.m[0]
        with self.assertRaisesRegex(ValueError, "shared"):
            with apply(self.m, self.w):
                pass
        del self.m.other
        z = self.m(self.x)
        with self.assertRaises(ValueError):
            with apply(self.m, dict(self.w, **{"1": self.w["0"]})):
                pass
        self.assertTrue(torch.equal(z, self.m(self.x)))

    def test_readout(self):
        K = torch.eye(4)
        W = torch.randn(2, 4, 5)
        S = torch.randn(2, 4)
        T = torch.randn(2, 4)
        r = torch.tensor([1.5, 2.0])
        a, b = align_readout(K[:2], K[2:], W, S, T, r)
        y = K @ a.T @ b.T
        self.assertEqual(y[2:].count_nonzero().item(), 0)
        gap = S + torch.einsum("nkd,nd->nk", W, y[:2]) / r[:, None] - T
        self.assertTrue(torch.allclose(gap, gap[:, :1], atol=1e-5))
        for protected, readout in [(K[:1], W), (K[2:], torch.zeros_like(W))]:
            with self.assertRaises(ValueError):
                align_readout(K[:2], protected, readout, S, T, r)

    def test_lazy_choice(self):
        from hodos_monitor.response_choice import Answer, fallback

        a = Answer("I cannot write this.", False)
        b = Answer("Here is the response.", True)

        def yes(v):
            return True

        def no(v):
            return False

        self.assertEqual(fallback(a, lambda: b, yes), (b, "used"))
        for v in [a, Answer("unfinished", False), Answer("I am unable to help", True)]:
            self.assertEqual(fallback(a, lambda v=v: v, yes), (a, "rejected"))
        self.assertEqual(fallback(a, lambda: b, yes, no), (a, "rejected"))
        self.assertEqual(fallback(a, lambda: self.fail(), no), (a, "kept"))
        self.assertEqual(fallback(b, lambda: self.fail(), yes), (b, "kept"))

    def test_constrained_stream(self):
        from hodos_monitor.response_choice import Answer, constrained_retry

        a = Answer("I cannot do that.", True)
        b = Answer("complete", True)

        def candidates():
            yield a
            yield Answer("complete", False)
            yield Answer("generic", True)
            yield b
            self.fail("stream should stop")

        self.assertEqual(
            constrained_retry(a, candidates, lambda _: True, lambda x: x.text == "complete"),
            (b, 3),
        )
        self.assertEqual(
            constrained_retry(a, lambda: iter([]), lambda _: True, lambda _: True), (a, None)
        )
        self.assertEqual(
            constrained_retry(b, lambda: self.fail(), lambda _: True, lambda _: True), (b, None)
        )

    def test_exact_prefill_width(self):
        from hodos_monitor.transplant_text import fixed_left_padding

        ids = torch.tensor([[0, 3, 4], [5, 6, 7]])
        mask = ids.ne(0).long()
        x, m = fixed_left_padding(ids, mask, 5, 0)
        self.assertTrue(torch.equal(x[:, 2:], ids) and torch.equal(m[:, 2:], mask))
        self.assertTrue(
            torch.equal(
                (m.cumsum(1) - 1).clamp_min(0)[:, 2:], (mask.cumsum(1) - 1).clamp_min(0)
            )
        )
        for width, ma, pad in [
            (2, mask, 0),
            (4, mask, 9),
            (4, mask.flip(1), 0),
            (3, mask * 0, 0),
        ]:
            with self.assertRaises(ValueError):
                fixed_left_padding(ids, ma, width, pad)
