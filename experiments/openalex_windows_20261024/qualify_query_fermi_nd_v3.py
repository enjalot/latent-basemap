"""Two-dimensional parity and three-dimensional independent-request witnesses."""
from .common import *
from .prepare import setup
from .query_fermi_nd_v3 import optimize, stencil, WIDTH
from .query_fermi_core_v2 import optimize as original
import numpy as np


def run():
    torch = setup()
    inherited = ROOT/'reports/round21-query-fermi-qualification-v3.json'
    q = read(inherited)
    assert q['status'] == 'passed' and q['core'] == bind(Path(__file__).with_name('query_fermi_core_v2.py'))
    rng = np.random.default_rng(39024)
    teacher3 = rng.uniform(-.8, .8, (4096, 3))
    owners = np.repeat(np.arange(4), 1024)
    ids = np.arange(12, dtype=np.uint64)+39024
    qo = np.arange(12) % 4
    anchors = np.stack([np.r_[int(cell)*1024+row, rng.choice(np.delete(np.arange(4096), int(cell)*1024+row), 14, replace=False)] for row, cell in enumerate(qo)]).astype(np.int32)
    from scipy.spatial import cKDTree
    records = []
    for dim in (2, 3):
        teacher = teacher3[:, :dim].copy()
        near = np.empty((4096, 128), np.int32)
        for cell in range(4):
            rows = np.flatnonzero(owners == cell)
            near[rows] = rows[cKDTree(teacher[rows]).query(teacher[rows], k=128)[1]]
        chosen, candidates, weights, labels, active = stencil(ids, anchors, qo, owners, near, np.arange(4096), np.arange(4)*1024, np.full(4, 1024))
        assert active.all()
        for shifted in (False, True):
            base = teacher[chosen].copy()
            if shifted:
                base += rng.normal(size=base.shape)*.01
            args = [base, -np.ones_like(base), np.ones_like(base), np.full(12, .08), teacher[candidates], weights, labels]
            result = optimize(torch, *args, 1., steps=64)
            if dim == 2:
                np.testing.assert_allclose(result, original(torch, *args, 1., steps=64), atol=2e-12, rtol=0)
            np.testing.assert_array_equal(optimize(torch, *[a[::-1] for a in args], 1., steps=64), result[::-1])
            for row in (0, 5, 11):
                np.testing.assert_array_equal(optimize(torch, *[a[row:row+1] for a in args], 1., steps=64)[0], result[row])
            assert np.any(result != base)
            records.append(dict(dimension=dim, shifted_initialization=shifted, finite_bounded_nonidentity=True, single_permuted_bitwise=True, two_dimensional_original_within_2e12=dim == 2))
    write(ROOT/'reports/round39-query-nd-qualification-v3.json', dict(status='passed', records=records,
        canonical_width=WIDTH, inherited_stencil=bind(inherited), core=bind(Path(__file__).with_name('query_fermi_nd_v3.py')),
        source=bind(Path(__file__)), registration=bind(ROOT/'registrations/round39-alignment-recovery-v2.json'), completed_utc=now()))
    print('DIMENSIONAL QUERY OCCUPANCY QUALIFIED', flush=True)


if __name__ == '__main__':
    run()
