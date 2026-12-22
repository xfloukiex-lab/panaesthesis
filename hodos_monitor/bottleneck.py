import torch

from .access import Edit, parameter
from .transplant import maps


@torch.no_grad()
def redirect(donor, recipient, dchain, rchain, dh, rh, row=0):
    """For a single scalar bottleneck followed by bias-free dense, ReLU and readout.
    ReLU(z)-ReLU(-z)=z. Only the odd component is matched.
    """
    d, h = maps(donor, dchain, dh)
    r, w = maps(recipient, rchain, rh)
    if (
        len(rchain) != 2
        or recipient.get_submodule(rchain[0]).out_features != 1
        or d.size(1) != r.size(1)
    ):
        raise ValueError("requires compatible scalar bottleneck")
    v, _ = maps(recipient, rchain[1:], rh)
    gain = (w[row] @ v).item()
    if abs(gain) < 1e-7:
        raise ValueError("zero odd response")
    q = (h[row] @ d)[None, :] / gain
    site = parameter(rchain[0] + ".weight")
    old = recipient.get_parameter(rchain[0] + ".weight")
    q = q.to(old)
    return Edit(site, q, "scalar odd component"), (q - old, old.new_ones((1, 1)))
