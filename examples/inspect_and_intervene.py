"""Inspect a live projection, compare two interventions and verify restoration."""

import torch
from torch import nn

from hodos_monitor.access import Site, instruments, parameter


@torch.no_grad()
def main():
    model = nn.Sequential(nn.Linear(2, 1, bias=False)).eval()
    model[0].weight.copy_(torch.tensor([[2.0, 3.0]]))
    x = torch.tensor([[1.0, 2.0], [1.0, 1.0]])

    scope, knife, guard = instruments(model)
    weight = parameter("0.weight", (0, 1))
    signal = Site("0", (slice(None), 1), "in.0")
    original = scope.read(weight)

    with scope.observe({"feature": signal, "output": Site("0")}) as observed:
        baseline = model(x)
    print("Second weight", original.item())
    print("Second feature", observed["feature"][0].tolist())
    print("Original output", observed["output"][0].flatten().tolist())

    with knife.cut(signal):
        cut = model(x)
    with knife.replace(weight, 0.0):
        replaced = model(x)
    torch.testing.assert_close(cut, replaced, rtol=0, atol=0)
    print("Output after either intervention", cut.flatten().tolist())

    # Only the first example exceeds the threshold. The second passes unchanged.
    with guard.block_where(signal, lambda feature: feature > 1) as events:
        gated = model(x)
    assert events[0]["blocked"] == 1
    assert torch.equal(gated[0], cut[0]) and torch.equal(gated[1], baseline[1])
    assert torch.equal(original, scope.read(weight)) and torch.equal(model(x), baseline)
    print("Original weight and output restored")


if __name__ == "__main__":
    main()
