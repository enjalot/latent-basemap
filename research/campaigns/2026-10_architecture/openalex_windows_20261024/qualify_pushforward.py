"""Replay coalesced particle mass against explicitly expanded references."""
from .common import *
from .prepare import setup
from .fermi_loss import Occupancy
from .pushforward_candidates import candidates
import numpy as np


def run():
    torch = setup()
    rng = np.random.default_rng(33024)
    n = 128
    owner = np.repeat([0, 1], n//2).astype(np.int32)
    centers = (np.arange(n)//8*8).astype(np.int32)
    world = rng.uniform(-.7, .7, (n, 2))
    positive = np.stack([np.array([((i//64)*64+(i+j)%64) for j in range(1, 16)]) for i in range(n)]).astype(np.int32)
    assert not (positive == np.arange(n)[:, None]).any()
    ci, valid, weights, labels, mass = candidates(world, owner, positive, centers)
    assert mass.sum() == n
    np.testing.assert_array_equal(weights.sum(axis=1), 63)
    np.testing.assert_array_equal(labels.sum(axis=1), 15)
    for i in range(n):
        refs = [j for j in range(n) if owner[j] == owner[i] and j != i]
        compressed = {}
        for j in refs:
            compressed[int(centers[j])] = compressed.get(int(centers[j]), 0)+1
        actual = {int(j): int(w) for j, w, active in zip(ci[i], weights[i], valid[i]) if active}
        assert actual == compressed
        positives = {}
        for j in positive[i]:
            positives[int(centers[j])] = positives.get(int(centers[j]), 0)+1
        assert {int(j): int(v) for j, v in zip(ci[i], labels[i]) if v} == positives
    def loss(points, query, compressed):
        q = points[centers[query]]
        if compressed:
            ix = ci[query]
            w = torch.as_tensor(weights[query:query+1], dtype=torch.float64, device='cuda')
            y = torch.as_tensor(labels[query:query+1], dtype=torch.float64, device='cuda')
        else:
            refs = np.array([j for j in range(n) if owner[j] == owner[query] and j != query])
            ix = centers[refs]
            w = torch.ones((1, len(refs)), dtype=torch.float64, device='cuda')
            y = torch.as_tensor(np.isin(refs, positive[query])[None], dtype=torch.float64, device='cuda')
        energy = ((q-points[ix]).square().sum(dim=1).clamp_min(1e-12)).log()[None]
        occupancy = Occupancy.apply(energy, w, .3, 15)
        return -(occupancy*y).sum()/15, occupancy
    checks = []
    for query in (0, 13, 71, 127):
        p = torch.tensor(world, dtype=torch.float64, device='cuda', requires_grad=True)
        a, pa = loss(p, query, True)
        a.backward()
        ga = p.grad.detach().clone()
        p.grad = None
        b, pb = loss(p, query, False)
        b.backward()
        err = float(abs(a-b).detach())
        gerr = float((ga-p.grad).abs().max())
        assert err < 1e-12 and gerr < 1e-10
        for col in np.flatnonzero(valid[query]):
            refs = np.array([j for j in range(n) if owner[j] == owner[query] and j != query])
            use = centers[refs] == ci[query, col]
            np.testing.assert_allclose(pa[0, col].detach().cpu(), pb[0, use].detach().cpu(), atol=1e-12, rtol=0)
        checks.append(dict(query=query, loss_error=err, coordinate_gradient_error=gerr))
    # A larger sparse field also conserves labels without double-counting appended groups.
    n2 = 1024
    own2 = np.repeat([0, 1], n2//2).astype(np.int32)
    cen2 = (np.arange(n2)//2*2).astype(np.int32)
    pos2 = np.stack([rng.choice(np.delete(np.arange((i//512)*512, (i//512+1)*512), i%512), 15, replace=False) for i in range(n2)])
    c2, v2, w2, l2, m2 = candidates(rng.normal(size=(n2, 2)), own2, pos2, cen2)
    for i in (0, 111, 1000):
        exact = c2[i, v2[i]]
        assert len(exact) == len(set(exact))
        assert sum(w2[i]) == sum(m2[exact])-1
        assert sum(l2[i]) == 15
        remaining = [j for j in range(n2) if own2[j] == own2[i] and j != i and cen2[j] not in exact]
        assert len(remaining) == 511-sum(w2[i])
    write(ROOT/'reports/round33-pushforward-qualification-v1.json', dict(status='passed',
        coalesced_vs_expanded_checks=checks, source_positive_multiplicities_exact=True,
        total_reference_mass_and_self_exclusion_exact=True, unique_exact_field_and_remaining_mass=True,
        core=bind(Path(__file__).with_name('pushforward_candidates.py')), occupancy=bind(Path(__file__).with_name('fermi_loss.py')),
        source=bind(Path(__file__)), registration=bind(ROOT/'registrations/round33-v1.json'), completed_utc=now()))
    print('PUSHFORWARD MASS QUALIFIED', flush=True)


if __name__ == '__main__':
    run()
