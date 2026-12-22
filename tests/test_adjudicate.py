import itertools
import math
import unittest

import torch
from torch import nn

from hodos_monitor.access import Edit, parameter
from hodos_monitor.adjudicate import (
    Evidence,
    affine_evidence,
    reject_only,
    verified_state,
    zero_error_limit,
)


class TestDecision(unittest.TestCase):
    def test_bruteforce(self):
        rng = torch.Generator().manual_seed(400)
        for repeat in range(10):
            g = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2])
            mapping = torch.stack([torch.randperm(3, generator=rng) for _ in g])
            e = Evidence(g, mapping)
            a, b = torch.randint(0, 3, (2, len(g)), generator=rng)
            if repeat % 2:
                e.witness(2, 1)
            d, ok = e.evaluate(a, b)
            bounds = []
            for answers in itertools.product(range(3), repeat=3):
                truth = (mapping == torch.tensor(answers)[g, None]).long().argmax(1)
                if repeat % 2 and truth[2] != 1:
                    continue
                win = (a != truth) & (b == truth)
                loss = (a == truth) & (b != truth)
                self.assertFalse((ok & ~win).any())
                bounds.append((int(win.sum() - loss.sum()), int(loss.sum())))
            self.assertEqual(
                [d["lower"], d["upper"], d["max_losses"]],
                [
                    min(z[0] for z in bounds),
                    max(z[0] for z in bounds),
                    max(z[1] for z in bounds),
                ],
            )

    def test_contract(self):
        x = torch.tensor([[0, 4, 8], [10, 16, 4], [10, 17, 4]])
        e = affine_evidence(x)
        self.assertEqual(e.count, 2)
        self.assertEqual(e.groups[0], e.groups[1])
        with self.assertRaises(ValueError):
            affine_evidence(x * 0)
        e.witness(0, 1)
        e.witness(1, 0)
        with self.assertRaises(ValueError):
            e.witness(1, 2)
        with self.assertRaises(ValueError):
            e.evaluate(x[:, 0], x[:, 0])

    def test_zero_error(self):
        for m in range(1, 20):
            for k in range(m + 1):
                expect = max(
                    j for j in range(m + 1) if math.comb(m - j, k) / math.comb(m, k) > 0.051
                )
                self.assertEqual(zero_error_limit(m, k, 0.051), expect)
        with self.assertRaises(ValueError):
            zero_error_limit(2, 5, 0.1)

    def test_insufficient_and_bad(self):
        x = torch.tensor([[0, 2, 4], [2, 4, 6], [0, 2, 6]])
        e = affine_evidence(x)
        a = torch.tensor([0, 0, 0])
        b = torch.tensor([1, 1, 1])
        self.assertEqual(e.request(a, [b], 1), [0])
        e.witness(0, 1)
        d, z = e.evaluate(a, b)
        self.assertFalse(d["accept"])
        self.assertEqual(d["unknown"], 1)
        self.assertEqual(z.tolist(), [True, True, False])
        e.witness(2, 0)
        d, z = e.evaluate(a, b)
        self.assertEqual(d["max_losses"], 1)
        self.assertFalse(d["accept"])

    def test_install_and_refuse(self):
        m = nn.Sequential(nn.Linear(1, 3, bias=False)).eval()
        x = torch.ones(4, 1)
        with torch.no_grad():
            m[0].weight.copy_(torch.tensor([[1.0], [0.0], [3.0]]))
        before = m(x)
        v = Edit(parameter("0.weight"), torch.tensor([[0.0], [1.0], [3.0]]))

        def trial(budget, edit=v):
            e = Evidence(torch.tensor([0, 0, 1, 1]), torch.tensor([[0, 1]] * 4))
            return verified_state(m, x, [0, 1], [edit], e, lambda j: 1, budget, chunk=2)

        self.assertIsNone(trial(1)[0])
        approved, d = trial(2)
        self.assertTrue(d["accept"])
        self.assertEqual(d["wins"], 4)
        self.assertIsNone(trial(2, Edit(v.site, v.value + 1))[0])
        self.assertTrue(torch.equal(before, m(x)))
        m.load_state_dict(approved)
        self.assertTrue((m(x)[:, 1] == 1).all())

    def test_reject_only(self):
        self.assertEqual(reject_only(13, [20], lambda x: x >= 10)[0], 13)
        self.assertEqual(reject_only(1, [4, 15, 20], lambda x: x >= 10)[0], 15)
        self.assertEqual(reject_only(1, [4], lambda x: x >= 10)[1], "abstain")

    def test_choose_and_controls(self):
        from hodos_monitor.adjudicate import choose_verified, plan_audit, verified_rows

        e = Evidence(torch.tensor([0, 0, 1]), torch.tensor([[0, 1]] * 3))
        a = torch.tensor([0, 0, 0])
        b = torch.tensor([1, 1, 0])
        d = {1: b, -1: a}
        self.assertEqual(plan_audit(e, a, d, 1), [0])
        self.assertIsNone(choose_verified(e, a, d)[0])
        e.witness(0, 1)
        self.assertEqual(choose_verified(e, a, d)[0], 1)
        self.assertEqual(verified_rows(e, a, b).tolist(), [True, True, False])
        self.assertIsNone(choose_verified(e, a, {1: b, -1: b})[0])
        with self.assertRaises(ValueError):
            plan_audit(e, a, {1: b}, 1)
