"""A fixed-cardinality, window-aware retrieval surrogate and its implicit gradient."""
from .common import *
from .prepare import setup
import numpy as np
import torch


class Occupancy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, energy, weight, temperature, count):
        active = weight > 0
        lower = torch.where(active, energy, torch.inf).min(dim=1).values-40*temperature
        upper = torch.where(active, energy, -torch.inf).max(dim=1).values+40*temperature
        for _ in range(48):
            middle = (lower+upper)*.5
            p = torch.sigmoid((middle[:, None]-energy)/temperature)*active
            small = (p*weight).sum(dim=1) < count
            lower = torch.where(small, middle, lower)
            upper = torch.where(small, upper, middle)
        p = torch.sigmoid(((lower+upper)[:, None]*.5-energy)/temperature)*active
        ctx.save_for_backward(p, weight)
        ctx.temperature = temperature
        return p

    @staticmethod
    def backward(ctx, gradient):
        p, weight = ctx.saved_tensors
        sensitivity = p*(1-p)/ctx.temperature
        denominator = (weight*sensitivity).sum(dim=1).clamp_min(1e-300)
        correction = (gradient*sensitivity).sum(dim=1)/denominator
        return sensitivity*(weight*correction[:, None]-gradient), None, None, None


def decode(base, delta, lower, upper):
    # Exact zero-displacement replay on the original FP64 coordinates.
    v = torch.tanh(delta.double())
    plus = torch.where(v < .5, base+v*(upper-base), upper+(1-v)*(base-upper))
    minus = torch.where(v > -.5, base+v*(base-lower), lower+(1+v)*(base-lower))
    return torch.where(v >= 0, plus, minus)


def qualify():
    setup()
    rng = np.random.default_rng(20261024)
    x = rng.normal(size=(3, 37))
    weights = rng.uniform(.5, 5, size=x.shape)
    weights[:, -4:] = 0
    label = rng.uniform(size=x.shape)
    label[:, -4:] = 0
    t = torch.tensor(x, dtype=torch.float64, device='cuda', requires_grad=True)
    w = torch.tensor(weights, dtype=torch.float64, device='cuda')
    g = torch.tensor(label, dtype=torch.float64, device='cuda')
    errors = []
    def scalar(values, temperature):
        out = []
        for row in range(len(values)):
            active = weights[row] > 0
            lo, hi = values[row, active].min()-40*temperature, values[row, active].max()+40*temperature
            for _ in range(80):
                mid = (lo+hi)/2
                p = 1/(1+np.exp((values[row]-mid)/temperature))*active
                if np.sum(p*weights[row]) < 15:
                    lo = mid
                else:
                    hi = mid
            out.append(1/(1+np.exp((values[row]-(lo+hi)/2)/temperature))*active)
        return np.array(out)
    for temperature in (.1, .3, .8):
        t.grad = None
        p = Occupancy.apply(t, w, temperature, 15)
        loss = (p*g).sum()
        loss.backward()
        np.testing.assert_allclose(p.detach().cpu(), scalar(x, temperature), rtol=0, atol=3e-12)
        np.testing.assert_allclose((p*w).sum(dim=1).detach().cpu(), 15, rtol=0, atol=2e-10)
        finite = np.zeros_like(x)
        for i in range(len(x)):
            for j in range(x.shape[1]):
                a, b = x.copy(), x.copy()
                a[i, j] += 1e-5
                b[i, j] -= 1e-5
                finite[i, j] = np.sum((scalar(a, temperature)-scalar(b, temperature))*label)/2e-5
        error = float(np.max(abs(finite-t.grad.cpu().numpy())))
        assert error < 2e-7
        np.testing.assert_allclose(t.grad.sum(dim=1).cpu(), 0, atol=1e-12, rtol=0)
        assert not t.grad[:, -4:].any()
        errors.append(dict(temperature=temperature, gradient_max_error=error))
    tied = Occupancy.apply(torch.zeros((1, 40), dtype=torch.float64, device='cuda'),
        torch.ones((1, 40), dtype=torch.float64, device='cuda'), .3, 15)
    np.testing.assert_allclose(tied.cpu(), 15/40, rtol=0, atol=1e-12)
    base = torch.tensor([[.2, -.4], [.9, .8]], dtype=torch.float64, device='cuda')
    delta = torch.zeros_like(base, dtype=torch.float32, requires_grad=True)
    np.testing.assert_array_equal(decode(base, delta, -torch.ones_like(base), torch.ones_like(base)).detach().cpu(), base.cpu())
    write(ROOT/'reports/round11-fermi-qualification-v1.json', dict(status='passed', finite_difference=errors,
        weighted_cardinality_equals_15=True, zero_weight_mask_gradient_zero=True, translation_gradient_sum_zero=True,
        equal_energy_fractional_occupancy=True, zero_displacement_parent_replay_exact=True,
        source=bind(Path(__file__)), registration=bind(ROOT/'registrations/round11-v1.json'), completed_utc=now()))
    print('CARDINALITY LOSS QUALIFIED', errors, flush=True)


if __name__ == '__main__':
    qualify()
