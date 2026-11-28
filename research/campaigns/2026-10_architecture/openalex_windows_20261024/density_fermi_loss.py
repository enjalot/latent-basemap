"""Weighted fixed-count retrieval at two source-neighbor scales."""
from .common import *
from .fermi_loss import Occupancy
import numpy as np
import torch


def retrieval(energy, weight, label4, label15, arm):
    assert arm in ('count4', 'mix4_15')
    p4 = Occupancy.apply(energy, weight, .1, 4)
    result = -(p4 * label4).sum(dim=1).mean() / 4
    occupancies = [(4, p4)]
    if arm == 'mix4_15':
        p15 = Occupancy.apply(energy, weight, .1, 15)
        result = .5 * result - .5 * (p15 * label15).sum(dim=1).mean() / 15
        occupancies.append((15, p15))
    return result, occupancies


def qualify():
    from .prepare import setup
    setup()
    rng = np.random.default_rng(20261026)
    x = rng.normal(0, .25, (3, 41))
    w = rng.uniform(.5, 3, x.shape); w[:, -3:] = 0
    l4 = np.zeros_like(x); l15 = np.zeros_like(x)
    l4[:, :4] = 1; l15[:, :15] = 1
    def scalar(a, count):
        result = []
        for row in range(len(a)):
            lo, hi = a[row, w[row]>0].min()-4, a[row, w[row]>0].max()+4
            for _ in range(80):
                mid = (lo+hi)/2
                p = 1/(1+np.exp((a[row]-mid)/.1))*(w[row]>0)
                if (p*w[row]).sum() < count: lo = mid
                else: hi = mid
            result.append(1/(1+np.exp((a[row]-(lo+hi)/2)/.1))*(w[row]>0))
        return np.array(result)
    def objective(a, arm):
        r = -(scalar(a,4)*l4).sum(axis=1).mean()/4
        return r if arm=='count4' else .5*r-.5*(scalar(a,15)*l15).sum(axis=1).mean()/15
    checks = []
    for arm in ('count4', 'mix4_15'):
        t = torch.tensor(x, dtype=torch.float64, device='cuda', requires_grad=True)
        wt, a, b = [torch.tensor(v,dtype=torch.float64,device='cuda') for v in (w,l4,l15)]
        loss, probabilities = retrieval(t,wt,a,b,arm); loss.backward()
        np.testing.assert_allclose(float(loss.detach()),objective(x,arm),atol=1e-12,rtol=0)
        for count, p in probabilities:
            np.testing.assert_allclose(p.detach().cpu(),scalar(x,count),atol=4e-12,rtol=0)
            np.testing.assert_allclose((p*wt).sum(dim=1).detach().cpu(),count,atol=2e-10,rtol=0)
        fd=np.zeros_like(x)
        for i in range(len(x)):
            for j in range(x.shape[1]):
                plus, minus=x.copy(),x.copy();plus[i,j]+=1e-5;minus[i,j]-=1e-5
                fd[i,j]=(objective(plus,arm)-objective(minus,arm))/2e-5
        error=float(np.max(abs(fd-t.grad.cpu().numpy())))
        assert error<2e-7 and not t.grad[:,-3:].any()
        np.testing.assert_allclose(t.grad.sum(dim=1).cpu(),0,atol=1e-12,rtol=0)
        checks.append(dict(arm=arm,gradient_max_error=error))
    write(ROOT/'reports/round26-density-loss-qualification-v1.json',dict(status='passed',checks=checks,
        scalar_objectives_replayed=True,weighted_counts_4_and_15=True,translation_invariant=True,
        masked_gradient_zero=True,source=bind(Path(__file__)),core=bind(Path(__file__).with_name('fermi_loss.py')),
        registration=bind(ROOT/'registrations/round26-v1.json'),completed_utc=now()))
    print('DENSITY LOSS QUALIFIED',checks,flush=True)


if __name__=='__main__':qualify()
