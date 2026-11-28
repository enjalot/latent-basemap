"""Dimension-generic independent occupancy relaxation with a matched2D replay."""
import numpy as np
from .fermi_loss import Occupancy
from .fermi_trust import decode
from .query_fermi_core_v2 import stencil, WIDTH


def optimize(torch, base, lower, upper, scale, coordinates, weights, labels, radius, steps=64):
    n, dimension = base.shape
    assert 0 < n <= WIDTH and dimension in (2, 3)
    def tensor(a):
        padded = np.repeat(np.asarray(a[:1]), WIDTH, axis=0)
        padded[:n] = a
        return torch.as_tensor(padded, dtype=torch.float64, device='cuda')
    b, lo, hi, s, target, w, y = map(tensor, (base, lower, upper, scale, coordinates, weights, labels))
    delta = torch.nn.Parameter(torch.zeros((WIDTH, dimension), dtype=torch.float64, device='cuda'))
    optimizer = torch.optim.Adam([delta], lr=.05)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        q = decode(b, delta, lo, hi, s, radius)
        energy = (((q[:, None]-target).square().sum(dim=2)/s[:, None].square()).clamp_min(1e-12)).log()
        probability = Occupancy.apply(energy, w, .1, 15)
        loss = -(probability*y).sum()/15+.01*((q-b)/s[:, None]).square().sum()/dimension
        loss.backward()
        optimizer.param_groups[0]['lr'] = .05*.5*(1+np.cos(np.pi*step/steps))
        optimizer.step()
    with torch.no_grad():
        value = decode(b, delta, lo, hi, s, radius)[:n].cpu().numpy()
    assert np.isfinite(value).all()
    assert (np.linalg.norm(value-base, axis=1)/scale <= radius+1e-10).all()
    assert ((value >= lower) & (value <= upper)).all()
    return value
