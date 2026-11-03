"""Canonical four-lane storage for independent three-dimensional occupancy."""
import numpy as np
from .fermi_loss import Occupancy
from .query_fermi_core_v2 import stencil, WIDTH, optimize as original2d


def optimize(torch, base, lower, upper, scale, coordinates, weights, labels, radius, steps=64):
    n, dimension = base.shape
    if dimension == 2:
        return original2d(torch, base, lower, upper, scale, coordinates, weights, labels, radius, steps)
    assert 0 < n <= WIDTH and dimension == 3
    def tensor(a, coordinate=False):
        a = np.asarray(a)
        if coordinate:
            full = np.zeros((*a.shape[:-1], 4), dtype=np.float64)
            full[..., :3] = a
            a = full
        padded = np.repeat(a[:1], WIDTH, axis=0)
        padded[:n] = a
        return torch.as_tensor(padded, dtype=torch.float64, device='cuda')
    b, lo, hi, target = [tensor(a, True) for a in (base, lower, upper, coordinates)]
    s, w, y = [tensor(a) for a in (scale, weights, labels)]
    delta = torch.nn.Parameter(torch.zeros((WIDTH, 4), dtype=torch.float64, device='cuda'))
    optimizer = torch.optim.Adam([delta], lr=.05)
    def decode():
        offset = s[:, None]*radius/np.sqrt(3)*torch.tanh(delta.double())
        return torch.clamp(b+offset, min=lo, max=hi)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        q = decode()
        energy = (((q[:, None]-target).square().sum(dim=2)/s[:, None].square()).clamp_min(1e-12)).log()
        probability = Occupancy.apply(energy, w, .1, 15)
        loss = -(probability*y).sum()/15+.01*((q-b)/s[:, None]).square().sum()/3
        loss.backward()
        optimizer.param_groups[0]['lr'] = .05*.5*(1+np.cos(np.pi*step/steps))
        optimizer.step()
    with torch.no_grad():
        full = decode()[:n].cpu().numpy()
    assert not full[:, 3].any()
    value = full[:, :3].copy()
    assert np.isfinite(value).all()
    assert (np.linalg.norm(value-base, axis=1)/scale <= radius+1e-10).all()
    assert ((value >= lower) & (value <= upper)).all()
    return value
