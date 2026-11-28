"""Independent tail arithmetic, adverse concentration, and ancestor fixtures."""
from .common import *
from .nested_tail import refine
from .nested_graph import refine as original_refine
from .graph_hierarchy import lower_tail
from .atlas_partition import floorplan
import numpy as np


def run():
    rng = np.random.default_rng(31024)
    errors = []
    for n in (1, 9, 10, 11, 101, 1024):
        values = rng.random(n)
        mass = .1*n
        ordered = sorted(values)
        expected = sum(max(0., min(1., mass-i))*x for i, x in enumerate(ordered))/mass
        errors.append(abs(lower_tail(values)-expected))
    assert max(errors) < 1e-14
    # A 90% mean can hide complete loss for the worst 10% in both children.
    side = np.repeat([0, 1], 10)
    before = np.full(20, 15)
    after = before.copy()
    after[[0, 10]] = 0
    retained = after/before
    assert after.sum()/before.sum() == .9
    assert min(lower_tail(retained[side == s]) for s in (0, 1)) == 0
    assert not min(lower_tail(retained[side == s]) for s in (0, 1)) >= .5
    knn = np.stack([np.array([j for j in range((i//16)*16, (i//16+1)*16) if j != i]) for i in range(64)])
    coarse = np.repeat([0, 1], 32).astype(np.int32)
    y = rng.normal(size=(64, 2))
    plo, phi, geometry = floorplan(y, coarse)
    original = original_refine(y, knn, coarse, geometry, np.ones(64), 'uniform', .9, 8, 8)
    zero = refine(y, knn, coarse, geometry, np.ones(64), 'uniform', .9, 8, 8, 0.)
    for a, b in zip(original[:4], zero[:4]):
        np.testing.assert_array_equal(a, b)
    for floor in (.5, .7):
        owner, lo, hi, ancestor, result = refine(y, knn, coarse, geometry, np.ones(64), 'uniform', .9, 8, 8, floor)
        assert len(lo) == 4 and (owner[knn] == owner[:, None]).all()
        np.testing.assert_array_equal(ancestor[owner], coarse)
        assert np.all(lo >= plo[ancestor]) and np.all(hi <= phi[ancestor])
        for old in (0, 1):
            take = ancestor == old
            np.testing.assert_allclose(np.prod(hi[take]-lo[take], axis=1)/np.prod(phi[old]-plo[old]),
                np.bincount(owner)[take]/32, atol=1e-13)
        assert all(min(d['chosen']['child_bottom10_relative_retention']) >= floor for d in result['decisions'] if d['accepted'])
    write(ROOT/'reports/round31-tail-qualification-v1.json', dict(status='passed',
        core=bind(Path(__file__).with_name('nested_tail.py')), source=bind(Path(__file__)),
        fractional_tail_independent_sorted_integral_error=max(errors),
        concentrated_loss_fixture_mean_passes_tail_rejects=True,
        zero_tail_floor_replays_original_partition_bitwise=True,
        clique_neighbors_ancestor_membership_and_area_replayed=True,
        registration=bind(ROOT/'registrations/round31-v1.json'), completed_utc=now()))
    print('TAIL HIERARCHY QUALIFIED', flush=True)


if __name__ == '__main__':
    run()
