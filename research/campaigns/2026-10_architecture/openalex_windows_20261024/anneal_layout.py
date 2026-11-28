"""Temperature-assisted graph matching on a fixed post-loss coordinate multiset."""
from .common import *
from .swap_layout_v3 import prepare_task
import numpy as np
import multiprocessing as mp
import time
import sys


def prepare():
    start = time.monotonic()
    regp = ROOT/'registrations/round16-v1.json'
    parent = read(regp)['parent']
    assert read(ROOT/'reports/round16-anneal-qualification-v1.json')['status'] == 'passed'
    fp = ROOT/'fits'/parent/'fit.json'
    fit = read(fp)
    p = read(fit['partition']['path'])
    out = ROOT/'data/slot-swaps'/parent
    out.mkdir(parents=True)
    with mp.get_context('spawn').Pool(4) as pool:
        records = list(pool.imap_unordered(prepare_task, [(parent, cell) for cell in range(p['realized_leaves'])]))
    records.sort(key=lambda r: r['cell'])
    write(out/'complete.json', dict(status='complete', parent=bind(fp), partition=fit['partition'], files=records,
        source_graph=bind(ROOT/'data/legacy255k/graph.json'), source=bind(Path(__file__)),
        topology_source=bind(Path(__file__).with_name('slot_swap.py')), registration=bind(regp),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))


def task(args):
    file, temperature, dose, seed, cell = args
    from .slot_anneal import optimize
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start = time.monotonic()
        g = np.load(file)
        perm, before, after, last, positive, negative, flat = optimize(g['source'], g['inptr'], g['incoming'],
            g['bptr'], g['bids'], g['bweights'], g['candidates'], len(g['rows'])*dose, seed+31*cell, temperature)
        return g['rows'], perm, dict(cell=cell, rows=len(perm), source_score_before=before,
            source_score_after=after, final_before_restore=last, positive_moves=positive,
            negative_moves=negative, plateau_moves=flat, seconds=time.monotonic()-start)


def run(temperature='0', dose='512', seed='42'):
    start = time.monotonic()
    temperature, dose, seed = float(temperature), int(dose), int(seed)
    regp = ROOT/'registrations/round16-v1.json'
    reg = read(regp)
    assert [temperature, dose, seed] in reg['cases']
    parent = reg['parent']
    fp = ROOT/'fits'/parent/'fit.json'
    fit = read(fp)
    p = read(fit['partition']['path'])
    owner = np.load(p['owner']['path'])
    gp = ROOT/'data/slot-swaps'/parent/'complete.json'
    graph = read(gp)
    assert graph['status'] == 'complete'
    perm, touched, details = np.arange(len(owner)), np.zeros(len(owner), bool), []
    with mp.get_context('spawn').Pool(4) as pool:
        jobs = [(r['file']['path'], temperature, dose, seed, r['cell']) for r in graph['files']]
        for rows, local, detail in pool.imap_unordered(task, jobs):
            assert not touched[rows].any()
            touched[rows] = True
            perm[rows] = rows[local]
            details.append(detail)
    assert touched.all()
    np.testing.assert_array_equal(np.sort(perm), np.arange(len(owner)))
    np.testing.assert_array_equal(owner[perm], owner)
    world = np.load(fit['coordinates']['path'])[perm]
    lo, hi = np.load(p['lower']['path']), np.load(p['upper']['path'])
    assert np.all((world >= lo[owner]) & (world < hi[owner]))
    name = parent+f'-anneal{temperature:g}-p{dose}-s{seed}'
    out = ROOT/'fits'/name
    out.mkdir()
    np.save(out/'coordinates.f64.npy', world)
    np.save(out/'local.f32.npy', np.load(fit['local']['path'])[perm])
    np.save(out/'permutation.i32.npy', perm.astype(np.int32))
    before = sum(d['source_score_before'] for d in details)/(15*len(owner))
    after = sum(d['source_score_after'] for d in details)/(15*len(owner))
    write(out/'fit.json', dict(status='complete', name=name, parent=bind(fp), partition=fit['partition'],
        coordinates=bind(out/'coordinates.f64.npy'), local=bind(out/'local.f32.npy'),
        local_coordinates_are_world=fit.get('local_coordinates_are_world', False),
        permutation=bind(out/'permutation.i32.npy'), engine='slot_anneal', temperature=temperature,
        dose=dose, seed=seed, source_training_recall_before=before, source_training_recall_after=after,
        coordinate_multiset_and_ownership_exact=True, worker_details=sorted(details, key=lambda d: d['cell']),
        optimizer='Semantic/local proposals; negative gains accepted exp(gain/T), Tquadraticdecay overfirst75%, final25%greedy. Plateau acceptance5%. Best source-objective snapshot eachNproposals plus initial/final retained.',
        caveat='Optimization heuristic with asymmetric proposals and cooling; no equilibrium sampling or detailed-balance claim.',
        source=bind(Path(__file__)), core=bind(Path(__file__).with_name('slot_anneal.py')), topology=bind(gp),
        registration=bind(regp), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('ANNEALED SLOT FIT', name, before, after, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare()
    else:
        run(*sys.argv[1:])
