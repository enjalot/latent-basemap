"""Qualify sparse row gradients, clocks and untouched-state invariants."""
from .common import *
from .row_adam_core import update, gather
from .fermi_trust import decode
from .fermi_loss import Occupancy
import numpy as np
import torch


def qualify(device):
    torch.manual_seed(20261024)
    dtype = torch.float64
    initial = torch.randn((19, 2), dtype=dtype, device=device)*.02
    rows = torch.arange(len(initial), device=device)
    errors = []
    for mode in ('localclock', 'maskedglobal'):
        x = initial.clone()
        m, v = torch.zeros_like(x), torch.zeros_like(x)
        clocks = torch.zeros(len(x), dtype=torch.long, device=device)
        expected = torch.nn.Parameter(initial.clone())
        optimizer = torch.optim.Adam([expected], lr=.02, foreach=False)
        for step in range(1, 18):
            gradient = torch.randn_like(x)*.3
            expected.grad = gradient.clone()
            optimizer.step()
            update(x, m, v, clocks, rows, gradient, .02, mode, step)
            error = float((x-expected.detach()).abs().max())
            assert error < 3e-13
            errors.append(error)
    # Each row's local clock must match a separate Adam instance even when visits skip global steps.
    x = initial.clone();m = torch.zeros_like(x);v = torch.zeros_like(x)
    clocks = torch.zeros(len(x), dtype=torch.long, device=device)
    independent = [torch.nn.Parameter(value.clone()) for value in initial]
    optimizers = [torch.optim.Adam([value], lr=.02, foreach=False) for value in independent]
    for step in range(1, 18):
        chosen = rows[(rows+step) % 4 == 0]
        gradient = torch.randn((len(chosen), 2), dtype=dtype, device=device)*.3
        untouched = rows[(rows+step) % 4 != 0]
        before = [a[untouched].clone() for a in (x, m, v, clocks)]
        update(x, m, v, clocks, chosen, gradient, .02, 'localclock', step)
        for j, row in enumerate(chosen.tolist()):
            independent[row].grad = gradient[j].clone();optimizers[row].step()
        for a, b in zip((x, m, v, clocks), before):
            assert torch.equal(a[untouched], b)
        assert float((x-torch.stack(independent)).abs().max()) < 3e-13
    # Duplicate anchors/candidates must aggregate the same gradient as a dense parameter.
    n = 73
    base = torch.randn((n, 2), dtype=dtype, device=device)*.1
    delta = (torch.randn_like(base)*.02).requires_grad_(True)
    lower, upper, scale = -torch.ones_like(base), torch.ones_like(base), torch.full((n,), .2, dtype=dtype, device=device)
    anchor = torch.tensor([0, 0, 7, 19], device=device)
    candidate = torch.randint(n, (4, 37), device=device)
    weight = torch.ones((4, 37), dtype=dtype, device=device)
    label = torch.zeros_like(weight);label[:, :15] = 1
    def loss(a, b):
        q = decode(base[anchor], a, lower[anchor], upper[anchor], scale[anchor], 1.)
        other = decode(base[candidate], b, lower[candidate], upper[candidate], scale[candidate], 1.)
        energy = ((q[:, None]-other).square().sum(dim=2)/scale[anchor, None].square()).clamp_min(1e-12).log()
        p = Occupancy.apply(energy, weight, .1, 15)
        return -(p*label).sum(dim=1).mean()/15+.01*((q-base[anchor])/scale[anchor, None]).square().mean()
    dense_loss = loss(delta[anchor], delta[candidate]);dense_loss.backward()
    unique, values, ai, ci = gather(delta, anchor, candidate)
    sparse_loss = loss(values[ai], values[ci]);sparse_loss.backward()
    assert float(abs(dense_loss-sparse_loss)) < 1e-14
    gradient_error = float((delta.grad[unique]-values.grad).abs().max())
    assert gradient_error < 2e-12
    absent = torch.ones(n, dtype=torch.bool, device=device);absent[unique] = False
    assert not delta.grad[absent].any()
    return dict(device=device, dense_adam_max_error=max(errors), gathered_gradient_max_error=gradient_error,
        independent_row_adam_replayed=True, inactive_values_moments_clocks_bitwise_unchanged=True,
        duplicate_interactions_aggregated=True)


def run():
    from .prepare import setup
    setup()
    records = [qualify(device) for device in ('cpu', 'cuda')]
    write(ROOT/'reports/round54-row-adam-qualification-v1.json', dict(status='passed', records=records,
        core=bind(Path(__file__).with_name('row_adam_core.py')), source=bind(Path(__file__)),
        occupancy=bind(Path(__file__).with_name('fermi_loss.py')), completed_utc=now()))
    print('ROW ADAM QUALIFIED', records, flush=True)


if __name__ == '__main__':
    run()
