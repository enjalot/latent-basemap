"""Graph-exclusion, query independence and matched cold solver witnesses."""
from .common import *
from . import reference_core as core
from .scheduler import validate
import numpy as np
import tempfile


def run():
    from threadpoolctl import threadpool_limits
    from experiments.openalex_windows_20261024.joint_cold_bh_core import task as old_cold
    rng = np.random.default_rng(20261024)
    n, nq = 48, 5
    x = rng.normal(size=(n+nq, 7))
    d2 = ((x[:, None] - x[None])**2).sum(-1)
    idx = np.argsort(d2, axis=1, kind='stable').astype(np.int32)
    rows = np.arange(n+nq, dtype=np.int32)
    kept, filtered = core.filter_references(rows, idx, n)
    expected = np.array([[j for j in row if j < n][:16] for row in idx[:n]])
    np.testing.assert_array_equal(filtered, expected)
    queries, anchors = core.query_anchors(rows, idx, n)
    np.testing.assert_array_equal(anchors, np.array([[j for j in row if j < n][:15] for row in idx[n:]]))
    world = rng.normal(size=(n+nq, 2))
    transform = dict(world_center=[.2, -.1], scale=.3)
    with tempfile.TemporaryDirectory(dir=ROOT/'data') as tmp, threadpool_limits(limits=1):
        tmp = Path(tmp)
        np.savez(tmp/'graph.npz', rows=rows, indices=idx)
        np.save(tmp/'initial.npy', world)
        args = (str(tmp/'graph.npz'), str(tmp/'initial.npy'), transform, 51, n, 42)
        warm = core.task((*args, 'warm250'))
        cold = core.task((*args, 'cold1000'))
        world[n:] = rng.normal(size=(nq, 2))*1e9
        np.save(tmp/'initial.npy', world)
        warm_changed = core.task((*args, 'warm250'))
        cold_changed = core.task((*args, 'cold1000'))
        np.testing.assert_array_equal(warm[1], warm_changed[1])
        np.testing.assert_array_equal(cold[1], cold_changed[1])
        np.savez(tmp/'references.npz', rows=kept, indices=filtered)
        old = old_cold((str(tmp/'references.npz'), str(tmp/'initial.npy'), 'tsne15_heavy', 42))
        np.testing.assert_array_equal(cold[1], old[1])
    campaign = read(ROOT/'campaign.json')
    sample = dict(id='qualification-fit', argv=[PYTHON, '-m', MODULE+'.reference_layout'],
        seconds=60, threads=2, memory_gib=2, disk_gib=.01, gpu=False, is_fit=True)
    validate(sample, campaign)
    rejected = []
    for changed in [dict(is_fit=False), dict(threads=25), dict(memory_gib=89), dict(env={'HOME':'bad'})]:
        try:
            validate({**sample, **changed}, campaign)
        except AssertionError:
            rejected.append(changed)
        else:
            raise AssertionError(('admission accepted invalid spec', changed))
    inherited = WINDOW/'reports/round43-bh-qualification-v1.json'
    iq = read(inherited)
    assert iq['status'] == 'passed' and bind(iq['core']['path']) == iq['core']
    write(ROOT/'reports/reference-core-qualification-v1.json', dict(status='passed',
        reference_graph_matches_independent_filter=True, zero_query_endpoints=True,
        query_coordinate_perturbation_warm_bitwise=True, query_coordinate_perturbation_cold_bitwise=True,
        cold_solver_matches_inherited_core_bitwise=True, invalid_admission_rejections=rejected,
        inherited_bh_qualification=bind(inherited), core=bind(Path(core.__file__)),
        source=bind(Path(__file__)), completed_utc=now()))


if __name__ == '__main__':
    run()
