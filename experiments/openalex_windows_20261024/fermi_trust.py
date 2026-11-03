"""Neighborhood-scale trust regions for the qualified occupancy surrogate."""
from .common import *
from .prepare import setup
import numpy as np
import torch


def decode(base, delta, lower, upper, scale, radius):
    offset = scale[..., None]*radius/np.sqrt(base.shape[-1])*torch.tanh(delta.double())
    return torch.clamp(base+offset, min=lower, max=upper)


def qualify():
    setup()
    original = ROOT/'reports/round11-fermi-qualification-v1.json'
    qualification = read(original)
    assert qualification['status'] == 'passed'
    assert bind(Path(__file__).with_name('fermi_loss.py')) == qualification['source']
    rng = np.random.default_rng(43)
    errors = []
    for dim in (2, 3):
        base = torch.tensor(rng.uniform(-.8, .8, (27, dim)), dtype=torch.float64, device='cuda')
        lower, upper = -torch.ones_like(base), torch.ones_like(base)
        scale = torch.tensor(rng.uniform(.001, .15, 27), dtype=torch.float64, device='cuda')
        for radius in (.25, 1.):
            zero = torch.zeros_like(base, requires_grad=True)
            np.testing.assert_array_equal(decode(base, zero, lower, upper, scale, radius).detach().cpu(), base.cpu())
            delta = torch.tensor(rng.normal(size=(27, dim)), dtype=torch.float64, device='cuda', requires_grad=True)
            actual = decode(base, delta, lower, upper, scale, radius)
            displacement = torch.linalg.vector_norm(actual-base, dim=-1)/scale
            assert (displacement <= radius+1e-10).all()
            assert ((actual >= lower) & (actual <= upper)).all()
            actual.sum().backward()
            finite = np.zeros((27, dim))
            for row in range(27):
                for col in range(dim):
                    a, b = delta.detach().clone(), delta.detach().clone()
                    a[row, col] += 1e-5
                    b[row, col] -= 1e-5
                    finite[row, col] = float((decode(base, a, lower, upper, scale, radius)-decode(base, b, lower, upper, scale, radius)).sum())/2e-5
            error = float(np.max(abs(finite-delta.grad.cpu().numpy())))
            assert error < 1e-9
            errors.append(dict(dimension=dim, radius=radius, gradient_max_error=error))
            for value in (-100., 100.):
                extreme = decode(base, torch.full_like(base, value), lower, upper, scale, radius)
                assert (torch.linalg.vector_norm(extreme-base, dim=-1)/scale <= radius+1e-10).all()
                assert ((extreme >= lower) & (extreme <= upper)).all()
    write(ROOT/'reports/round13-trust-qualification-v1.json', dict(status='passed', finite_difference=errors,
        zero_displacement_exact=True, euclidean_displacement_cap_verified=True, tile_containment_verified=True,
        occupancy_qualification=bind(original), source=bind(Path(__file__)),
        registration=bind(ROOT/'registrations/round13-v1.json'), completed_utc=now()))
    print('NEIGHBORHOOD TRUST REGIONS QUALIFIED', flush=True)


if __name__ == '__main__':
    qualify()
