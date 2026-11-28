"""Registered reference-only fits, independently inserted queries scored later."""
from .common import *
from .reference_core import task
import numpy as np
import multiprocessing as mp
import sys
import time


def run(registration, arm):
    start = time.monotonic()
    rp = Path(registration)
    reg = read(rp)
    assert arm in reg['arms']
    qualification = ROOT/'reports/reference-core-qualification-v1.json'
    q = read(qualification)
    assert q['status'] == 'passed'
    assert q['core'] == bind(Path(__file__).with_name('reference_core.py'))
    pf = Path(reg['partition']['path'])
    assert bind(pf) == reg['partition']
    p = read(pf)
    n = p['reference_count']
    nq = p['point_count'] - n
    assert n == reg['reference_count'] and p['query_offset'] == n
    gf = Path(reg['graph']['path'])
    assert bind(gf) == reg['graph']
    g = read(gf)
    assert g['partition'] == bind(pf)
    original = read(p['original_teacher']['path'])
    assert bind(p['original_teacher']['path']) == p['original_teacher']
    op = read(original['partition']['path'])
    assert bind(original['partition']['path']) == original['partition']
    populations = np.bincount(np.load(op['owner']['path']))
    transforms = {int(t['owner']): t for t in original['transforms']}
    for key in ['initial', 'owner', 'lower', 'upper', 'ids']:
        assert bind(p[key]['path']) == p[key]
    initial_path = p['initial']['path']
    initial = np.load(initial_path, mmap_mode='r')
    owner = np.load(p['owner']['path'])
    name = reg['names'][arm]
    out = ROOT/'fits'/name
    out.mkdir()
    local = np.empty((n, p['dimension']), np.float32)
    source = np.empty((nq, 15), np.int32)
    seen, qseen = np.zeros(n, bool), np.zeros(nq, bool)
    tasks = []
    for i, f in enumerate(g['files']):
        assert bind(f['path']) == f
        cell = int(Path(f['path']).stem.removeprefix('leaf'))
        tasks.append((f['path'], initial_path, transforms[cell],
            int(populations[cell]), n, reg['seed']+i, arm))
    costs = []
    with mp.get_context('spawn').Pool(reg['workers']) as pool:
        for i, (rows, value, queries, anchors, seconds, factor) in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
            assert not seen[rows].any() and not qseen[queries-n].any()
            seen[rows] = True
            qseen[queries-n] = True
            local[rows] = value
            source[queries-n] = anchors
            costs.append(seconds)
            write(out/'progress.json', dict(completed=i+1, total=len(tasks), elapsed_seconds=time.monotonic()-start,
                worker_seconds=sum(costs), updated_utc=now()))
            if i % 32 == 0:
                print('REFERENCE', arm, i+1, len(tasks), time.monotonic()-start, flush=True)
    assert seen.all() and qseen.all()
    from experiments.openalex_windows_20261024.train import pack
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    world, packed = pack(local, p, owner[:n])
    audit = Rectangles(p).audit(initial[:n], world)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    assert np.all(owner[source] == owner[n:, None])
    for filename, value in [('coordinates.f64.npy', world), ('local.f32.npy', local), ('query_source15.i32.npy', source)]:
        np.save(out/filename, value)
    write(out/'fit.json', dict(status='complete', name=name, partition=bind(pf), coordinates=bind(out/'coordinates.f64.npy'),
        local=bind(out/'local.f32.npy'), query_source15=bind(out/'query_source15.i32.npy'), reference_count=n,
        reference_role=p['reference_role'], query_count=nq, panel=p['panel'], fitted_rows=n,
        query_interactions=False, all_evaluated_queries_fitted=False, query_rows_in_affinities=0,
        query_rows_in_repulsion=0, dimension=p['dimension'], tsne_updates=250 if arm == 'warm250' else 1000,
        initialization=p['initial'], initial_query_rows_excluded=True, mode='Reference-only fit; independent query extension.',
        transforms=packed, containment=audit, worker_seconds=sum(costs), elapsed_seconds=time.monotonic()-start,
        qualification=bind(qualification), registration=bind(rp), arm=arm, seed=reg['seed'],
        source=bind(Path(__file__)), core=bind(Path(__file__).with_name('reference_core.py')), completed_utc=now()))
    print('REFERENCE COMPLETE', name, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
