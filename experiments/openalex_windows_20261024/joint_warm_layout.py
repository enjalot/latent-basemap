"""Bounded joint refinement from existing teacher coordinates in local units."""
from .common import *
from .joint_warm_core import task
import numpy as np
import multiprocessing as mp
import sys
import time


def run(panel, arm, workers='4'):
    start = time.monotonic()
    workers = int(workers)
    rp = ROOT/'registrations/round40-v1.json'
    reg = read(rp)
    assert arm in reg['arms']
    assert workers == reg['workers'][panel]
    if panel == 'projection-8000000':
        selection = read(ROOT/'registrations/round40-large-selection-v1.json')
        assert selection['launch_large'] and selection['arm'] == arm
    name = reg['fit_names'][panel][arm]
    graph_name = reg['names'][panel]
    pf = ROOT/'partitions'/graph_name/'partition.json'
    p = read(pf)
    graph = ROOT/'data/local-graphs'/graph_name/'complete.json'
    g = read(graph)
    assert g['status'] == 'complete' and g['partition'] == bind(pf)
    qualification = ROOT/'reports/round40-warm-qualification-v1.json'
    q = read(qualification)
    assert q['status'] == 'passed' and q['core'] == bind(Path(__file__).with_name('joint_warm_core.py'))
    original = read(p['original_teacher']['path'])
    assert bind(p['original_teacher']['path']) == p['original_teacher']
    original_partition = read(original['partition']['path'])
    original_owner = np.load(original_partition['owner']['path'])
    populations = np.bincount(original_owner)
    transforms = {int(t['owner']): t for t in original['transforms']}
    initial_path = p['initial']['path']
    assert bind(initial_path) == p['initial']
    initial = np.load(initial_path, mmap_mode='r')
    owner = np.load(p['owner']['path'])
    out = ROOT/'fits'/name
    out.mkdir()
    (out/'leaves').mkdir()
    local = np.empty(initial.shape, np.float32)
    touched = np.zeros(len(initial), bool)
    tasks = []
    for i, f in enumerate(g['files']):
        cell = int(Path(f['path']).stem.removeprefix('leaf'))
        tasks.append((f['path'], initial_path, transforms[cell], int(populations[cell]), arm, 42+i))
    costs, diagnostics = [], []
    with mp.get_context('spawn').Pool(workers) as pool:
        for i, (rows, value, seconds, diagnostic) in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
            assert not touched[rows].any() and len(np.unique(owner[rows])) == 1
            local[rows], touched[rows] = value, True
            costs.append(seconds)
            diagnostics.append(dict(owner=int(owner[rows[0]]), **diagnostic))
            np.savez(out/'leaves'/f'firstrow{int(rows[0]):08d}.npz', rows=rows, coordinates=value)
            progress = dict(completed=i+1, total=len(tasks), completed_points=int(touched.sum()),
                worker_seconds=float(sum(costs)), elapsed_seconds=time.monotonic()-start, updated_utc=now())
            write(out/'progress.json', progress)
            if i % 16 == 0:
                print('WARM JOINT FIT', panel, arm, progress, flush=True)
    assert touched.all()
    from .train import pack
    world, packed_transforms = pack(local, p, owner)
    from .scale_geometry import Rectangles
    audit = Rectangles(p).audit(initial, world)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    np.save(out/'local.f32.npy', local)
    np.save(out/'coordinates.f64.npy', world)
    write(out/'fit.json', dict(status='complete', name=name, partition=bind(pf),
        coordinates=bind(out/'coordinates.f64.npy'), local=bind(out/'local.f32.npy'),
        engine='joint_warm_tsne15_heavy', tsne_updates=250, dimension=2, arm=arm,
        fitted_rows=len(initial), reference_count=p['reference_count'], query_count=4096,
        query_offset=p['reference_count'], reference_role=p['reference_role'], panel=panel,
        mode='Joint transductive reference/query relayout; not independent unseen insertion',
        query_interactions=True, all_evaluated_queries_fitted=True, evaluation_truth_used=False,
        frozen_owners_preserved=True, containment=audit, transforms=packed_transforms,
        local_graph=bind(graph), initialization=p['initial'], initialization_diagnostics=diagnostics,
        worker_seconds=float(sum(costs)), worker_seconds_quantiles=np.quantile(costs, [0,.5,.95,1]).tolist(),
        original_teacher=p['original_teacher'], original_partition=p['original_partition'],
        source=bind(Path(__file__)), core=bind(Path(__file__).with_name('joint_warm_core.py')),
        registration=bind(rp), qualification=bind(qualification),
        elapsed_seconds=time.monotonic()-start, completed_utc=now(), protected_roles_opened=False))
    print('WARM JOINT FIT COMPLETE', panel, arm, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
