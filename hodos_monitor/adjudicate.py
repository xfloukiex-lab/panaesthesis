"""Decision layer independent of torch hooks and task equations. CPU-only finite sets."""

from dataclasses import dataclass

import torch


def need(cond, msg):
    if not cond:
        raise ValueError(msg)


def reject_only(stock, alternatives, allowed):
    """Keep any admissible original. An admissible replacement need not be correct."""
    if allowed(stock):
        return stock, "keep"
    for i, v in enumerate(alternatives):
        if allowed(v):
            return v, "trial" + str(i)
    return stock, "abstain"


@dataclass
class Evidence:
    groups: torch.Tensor
    # For each input and class, the corresponding canonical class in its equivalence group.
    mapping: torch.Tensor

    def __post_init__(self):
        g, m = self.groups, self.mapping
        need(
            g.device.type == m.device.type == "cpu" and g.dtype == m.dtype == torch.long,
            "CPU long",
        )
        need(g.ndim == 1 and m.ndim == 2 and len(g) == len(m) > 0 and m.size(1) > 1, "shape")
        need(
            g.min() == 0 and g.max() < len(g) and g.unique().numel() == int(g.max()) + 1,
            "dense groups",
        )
        need((m.sort(1).values == torch.arange(m.size(1))).all(), "class bijection")
        self.count = int(g.max()) + 1
        self.first = torch.full((self.count,), len(g), dtype=torch.long)
        self.first.scatter_reduce_(0, g, torch.arange(len(g)), reduce="amin")
        self.known = torch.full((self.count,), -1, dtype=torch.long)
        self.valid = True

    def witness(self, row, label):
        need(self.valid, "invalidated")
        need(
            type(row) is int
            and type(label) is int
            and 0 <= row < len(self.groups)
            and 0 <= label < self.mapping.size(1),
            "witness",
        )
        i = int(self.groups[row])
        answer = int(self.mapping[row, label])
        if int(self.known[i]) not in (-1, answer):
            self.valid = False
            raise ValueError("conflicting trusted observations")
        self.known[i] = answer

    def canon(self, y):
        need(
            y.device.type == "cpu" and y.dtype == torch.long and y.shape == self.groups.shape,
            "class shape",
        )
        need(y.min() >= 0 and y.max() < self.mapping.size(1), "class outside vocabulary")
        return self.mapping.gather(1, y[:, None]).flatten()

    def request(self, stock, candidates, budget):
        need(self.valid and type(budget) is int and budget >= 0, "budget or contradiction")
        self.canon(stock)
        counts = torch.zeros(self.count, dtype=torch.long)
        for y in candidates:
            self.canon(y)
            counts += torch.bincount(self.groups[y != stock], minlength=self.count)
        counts[self.known >= 0] = 0
        order = counts.argsort(descending=True, stable=True)
        return self.first[order[counts[order] > 0][:budget]].tolist()

    def evaluate(self, stock, proposal):
        need(self.valid, "invalidated")
        a = self.canon(stock)
        b = self.canon(proposal)
        change = a != b
        truth = self.known[self.groups]
        known = truth >= 0
        ok = change & (b == truth)
        loss = change & (a == truth)
        # Tight min/max advantage and worst losses over assignments consistent with witnesses.
        jump = torch.zeros((self.count, self.mapping.size(1)), dtype=torch.long)
        for labels, sign in [(a, -1), (b, 1)]:
            jump.index_put_(
                (self.groups, labels), torch.full_like(labels, sign), accumulate=True
            )
        counts = torch.bincount(
            (self.groups[change] * self.mapping.size(1) + a[change]), minlength=jump.numel()
        ).reshape_as(jump)
        free = self.known < 0
        net = int(ok.sum() - loss.sum())
        lower = net + int(jump[free].amin(1).sum())
        upper = net + int(jump[free].amax(1).sum())
        worst = int(loss.sum() + counts[free].amax(1).sum())
        detail = dict(
            changes=int(change.sum()),
            unknown=int((change & ~known).sum()),
            wins=int(ok.sum()),
            losses=int(loss.sum()),
            lower=lower,
            upper=upper,
            max_losses=worst,
            accept=lower > 0 and worst == 0 and bool((~change | ok).all()),
        )
        return detail, ok


def affine_evidence(x):
    """Positive common scale, shift and permutation must preserve the selected identity."""
    need(
        x.dtype == torch.long
        and x.device.type == "cpu"
        and x.ndim == 2
        and x.size(1) > 1
        and len(x) > 0,
        "integer rows",
    )
    need(x.min() >= -(1 << 60) and x.max() < 1 << 60, "range")
    v, j = x.sort(1)
    d = v[:, 1:] - v[:, :-1]
    need(d.min() > 0, "ties need additional semantics")
    unit = d[:, 0]
    for k in range(1, d.size(1)):
        unit = torch.gcd(unit, d[:, k])
    # Mixed-radix coordinates with overflow-safe fallback for large alphabets.
    d = d // unit[:, None]
    base = int(d.max()) + 1
    if base ** d.size(1) < 2**62:
        code = d[:, 0]
        for k in range(1, d.size(1)):
            code = code * base + d[:, k]
        _, group = code.unique(sorted=True, return_inverse=True)
    else:
        _, group = d.unique(dim=0, sorted=True, return_inverse=True)
    return Evidence(group, j.argsort(1))


@torch.no_grad()
def verified_state(model, x, columns, edits, evidence, ask, budget, *, chunk=4096):
    """Scoped test and release of a CPU classifier state on a specified finite input set.
    Caller owns the equivalence contract, row alignment and trusted reference callback.
    Return a state and decision record. A rejected change has no state.
    The caller owns any checkpoint writes.
    """
    from copy import deepcopy

    from .access import instruments
    from .coupled import apply_all

    need(
        not model.training
        and type(chunk) is int
        and chunk > 0
        and len(x) == len(evidence.groups),
        "eval and ordered inputs",
    )

    def run():
        y = torch.cat([model(b) for b in x.split(chunk)]).detach().cpu()
        need(y.ndim == 2 and torch.isfinite(y).all() and len(y) == len(x), "finite classifier")
        return y

    base = run()
    need(
        len(columns) == evidence.mapping.size(1)
        and len(set(columns)) == len(columns)
        and all(type(c) is int and 0 <= c < base.size(1) for c in columns),
        "output group",
    )
    need(
        len(edits) > 0 and all(e.site.signal.startswith("param.") for e in edits),
        "weight proposals only",
    )
    keep = [i for i in range(base.size(1)) if i not in columns]
    s, k, _ = instruments(model)
    original = [s.read(e.site) for e in edits]

    def restored():
        need(
            all(torch.equal(s.read(e.site), w) for e, w in zip(edits, original))
            and torch.equal(run(), base),
            "restoration",
        )

    with apply_all(k, edits):
        trial = run()
    restored()
    if not torch.equal(base[:, keep], trial[:, keep]):
        return None, dict(accept=False, reason="protected outputs", requests=[])
    old = base[:, columns].argmax(1)
    new = trial[:, columns].argmax(1)
    req = evidence.request(old, [new], budget)
    calls = []
    for j in req:
        y = ask(j)
        if y is None:
            break
        evidence.witness(j, y)
        calls.append([j, y])
        detail, _ = evidence.evaluate(old, new)
        if detail["wins"] + detail["unknown"] < detail["changes"]:
            break
    detail, _ = evidence.evaluate(old, new)
    detail["requests"] = calls
    if not detail["accept"]:
        return None, detail
    with apply_all(k, edits):
        need(torch.equal(run(), trial), "proposal mismatch")
        release = deepcopy(model.state_dict())
    restored()
    return release, detail


def zero_error_limit(total, sampled, alpha):
    """Upper confidence count for zero failures in a random sample, without replacement.
    Only for a prespecified fixed population and fixed sample size, including any multiplicity adjustment.
    """
    import math

    need(
        type(total) is int and type(sampled) is int and 0 <= sampled <= total and 0 < alpha < 1,
        "audit inputs",
    )
    if sampled == 0:
        return total
    low, high = 0, total - sampled + 1
    threshold = math.log(alpha)
    while low + 1 < high:
        mid = (low + high) // 2
        lp = math.fsum(math.log1p(-mid / (total - j)) for j in range(sampled))
        if lp > threshold:
            low = mid
        else:
            high = mid
    return low


def verified_rows(evidence, stock, trial):
    """For new inputs, include cached witness rows when forming groups and never change an unverified choice."""
    _, mask = evidence.evaluate(stock, trial)
    return mask


def plan_audit(evidence, old, outputs, budget):
    """Freeze which specific reference cases to request. Give all positive magnitudes equal priority."""
    need(
        set(outputs) and all(type(i) is int and i != 0 and -i in outputs for i in outputs),
        "signed pairs required",
    )
    return evidence.request(old, [v for i, v in outputs.items() if i > 0], budget)


def choose_verified(evidence, old, outputs):
    """Keys +1, +2, ... represent a fixed descending ladder. Negative keys are paired controls."""
    plan_audit(evidence, old, outputs, 0)
    details = {k: evidence.evaluate(old, v)[0] for k, v in outputs.items()}

    def best(sign):
        candidates = [k for k, d in details.items() if d["accept"] and k * sign > 0]
        return max(candidates, key=lambda k: (details[k]["wins"], -abs(k)), default=None)

    good, control = best(1), best(-1)
    if (
        good is not None
        and control is not None
        and details[control]["wins"] >= details[good]["wins"]
    ):
        good = None
    return good, details
