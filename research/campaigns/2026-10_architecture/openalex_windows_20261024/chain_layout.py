"""Matched-cost compound-move screens in two-dimensional tiles and 3D voxels."""
from .common import *
from .swap_layout_v3 import prepare_task
import multiprocessing as mp
import numpy as np
import sys
import time


def prepare(parent):
    start = time.monotonic()
    regp = ROOT/'registrations/round10-v1.json'
    assert parent in read(regp)['parents']
    assert read(ROOT/'reports/round10-chain-qualification-v1.json')['status'] == 'passed'
    fp = ROOT/'fits'/parent/'fit.json'
    fit = read(fp)
    partition = read(fit['partition']['path'])
    out = ROOT/'data/slot-swaps'/parent
    assert not out.exists()
    out.mkdir(parents=True)
    with mp.get_context('spawn').Pool(4) as pool:
        records = list(pool.imap_unordered(prepare_task, [(parent, i) for i in range(partition['realized_leaves'])]))
    records.sort(key=lambda r: r['cell'])
    write(out/'complete.json', dict(status='complete', parent=bind(fp), partition=fit['partition'], files=records,
        source_graph=bind(ROOT/'data/legacy255k/graph.json'), source=bind(Path(__file__)),
        topology_source=bind(Path(__file__).with_name('slot_swap.py')),
        preparation_source=bind(Path(__file__).with_name('swap_layout_v3.py')),
        registration=bind(regp), elapsed_seconds=time.monotonic()-start, completed_utc=now()))


def task(args):
    path, depth, dose, seed, cell = args
    from .slot_chain import optimize
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start = time.monotonic()
        g = np.load(path)
        perm, before, after, accepted, zero, used, attempts = optimize(g['source'], g['inptr'], g['incoming'],
            g['bptr'], g['bids'], g['bweights'], g['candidates'], len(g['rows'])*dose, seed+31*cell, depth)
        np.testing.assert_array_equal(np.sort(perm), np.arange(len(perm)))
        return g['rows'], perm, dict(cell=cell, rows=len(perm), source_score_before=before, source_score_after=after,
            positive_moves_by_size=accepted.tolist(), plateau_moves=int(zero), gain_evaluations=int(used),
            attempted_chains=int(attempts), elapsed_seconds=time.monotonic()-start)


def run(parent, depth='4', dose='256', seed='42'):
    start = time.monotonic()
    depth, dose, seed = int(depth), int(dose), int(seed)
    regp = ROOT/'registrations/round10-v1.json'
    reg = read(regp)
    assert [parent, depth, dose] in reg['cases']
    gp = ROOT/'data/slot-swaps'/parent/'complete.json'
    graph = read(gp)
    assert graph['status'] == 'complete'
    fp = ROOT/'fits'/parent/'fit.json'
    fit = read(fp)
    partition = read(fit['partition']['path'])
    owner = np.load(partition['owner']['path'])
    perm, touched, details = np.arange(len(owner)), np.zeros(len(owner), bool), []
    jobs = [(r['file']['path'], depth, dose, seed, r['cell']) for r in graph['files']]
    with mp.get_context('spawn').Pool(4) as pool:
        for rows, local, detail in pool.imap_unordered(task, jobs):
            assert not touched[rows].any()
            touched[rows] = True
            perm[rows] = rows[local]
            details.append(detail)
    assert touched.all()
    np.testing.assert_array_equal(np.sort(perm), np.arange(len(owner)))
    np.testing.assert_array_equal(owner[perm], owner)
    old = np.load(fit['coordinates']['path'])
    world = old[perm]
    lo, hi = np.load(partition['lower']['path']), np.load(partition['upper']['path'])
    assert np.all((world >= lo[owner]) & (world < hi[owner]))
    name = parent+f'-chain{depth}-e{dose}-s{seed}'
    out = ROOT/'fits'/name
    out.mkdir()
    np.save(out/'coordinates.f64.npy', world)
    np.save(out/'local.f32.npy', np.load(fit['local']['path'])[perm])
    np.save(out/'permutation.i32.npy', perm.astype(np.int32))
    details.sort(key=lambda r: r['cell'])
    before = sum(r['source_score_before'] for r in details)/(15*len(owner))
    after = sum(r['source_score_after'] for r in details)/(15*len(owner))
    write(out/'fit.json', dict(status='complete', name=name, parent=bind(fp), partition=fit['partition'],
        coordinates=bind(out/'coordinates.f64.npy'), local=bind(out/'local.f32.npy'), permutation=bind(out/'permutation.i32.npy'),
        engine='slot_chain'+str(depth), max_chain_depth=depth, gain_evaluations_per_point=dose, seed=seed,
        source_training_recall_before=before, source_training_recall_after=after, topology=bind(gp), worker_details=details,
        coordinate_multiset_and_ownership_exact=True, changed_fraction=float((perm != np.arange(len(perm))).mean()),
        optimizer='Build semantic/local displacement chain; evaluate each prefix as a closed cycle; accept best positive gain, or5%zero. Negative prefixes allowed in proposals; accepted objective never decreases.',
        cost_comparison='Matched number of exact gain evaluations, not identical edge operations or wall time. Actual worker/job costs retained.',
        source=bind(Path(__file__)), core=bind(Path(__file__).with_name('slot_chain.py')), registration=bind(regp),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('COMPOUND EXCHANGE FIT', name, before, after, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare(sys.argv[2])
    else:
        run(*sys.argv[1:])
