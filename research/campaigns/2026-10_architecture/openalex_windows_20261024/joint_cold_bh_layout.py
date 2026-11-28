"""Joint point refinement, independently inside every frozen hierarchy leaf."""
from .common import *
from .joint_cold_bh_core import task
import numpy as np
import multiprocessing as mp
import sys
import time


def run(panel, workers='8'):
    start = time.monotonic()
    workers = int(workers)
    assert workers in (8, 16)
    rp = ROOT/'registrations/round44-v1.json'
    reg = read(rp)
    assert workers == reg['workers'][panel]
    name = reg['names'][panel]
    graph_name = reg['graphs'][panel]
    qualification = ROOT/'reports/round44-cold-bh-qualification-v1.json'
    q = read(qualification)
    assert q['status'] == 'passed' and q['core'] == bind(Path(__file__).with_name('joint_cold_bh_core.py'))
    if panel == 'projection-8000000':
        assert read(ROOT/'registrations/round44-large-selection-v1.json')['launch_large']
    pf = ROOT/'partitions'/graph_name/'partition.json'
    p = read(pf)
    graph = ROOT/'data/local-graphs'/graph_name/'complete.json'
    g = read(graph)
    assert g['status'] == 'complete' and g['partition'] == bind(pf)
    initial_path = p['initial']['path']
    assert bind(initial_path) == p['initial']
    initial = np.load(initial_path, mmap_mode='r')
    out = ROOT/'fits'/name
    out.mkdir()
    (out/'leaves').mkdir()
    local = np.empty(initial.shape, np.float32)
    touched = np.zeros(len(initial), bool)
    tasks = [(f['path'], initial_path, 'tsne15_heavy', 42+i) for i, f in enumerate(g['files'])]
    costs = []
    with mp.get_context('spawn').Pool(workers) as pool:
        for i, (rows, value, seconds) in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
            assert not touched[rows].any()
            local[rows], touched[rows] = value, True
            costs.append(seconds)
            np.savez(out/'leaves'/f'firstrow{int(rows[0]):08d}.npz', rows=rows, coordinates=value)
            progress = dict(completed=i+1, total=len(tasks), completed_points=int(touched.sum()),
                worker_seconds=float(sum(costs)), elapsed_seconds=time.monotonic()-start, updated_utc=now())
            write(out/'progress.json', progress)
            if i % 16 == 0:
                print('JOINT FIT', panel, progress, flush=True)
    assert touched.all()
    from .train import pack
    owner = np.load(p['owner']['path'])
    world, transforms = pack(local, p, owner)
    from .scale_geometry import Rectangles
    audit = Rectangles(p).audit(initial, world)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    np.save(out/'local.f32.npy', local)
    np.save(out/'coordinates.f64.npy', world)
    import importlib.metadata as metadata
    write(out/'fit.json', dict(status='complete', name=name, partition=bind(pf),
        coordinates=bind(out/'coordinates.f64.npy'), local=bind(out/'local.f32.npy'),
        engine='joint_bh_tsne15_heavy', negative_gradient_method='bh', theta=.5, tsne_updates=1000, dimension=2,
        fitted_rows=len(initial), reference_count=p['reference_count'], query_count=4096,
        query_offset=p['reference_count'], reference_role=p['reference_role'], panel=panel,
        mode='Joint transductive reference/query relayout; not independent unseen insertion',
        query_interactions=True, all_evaluated_queries_fitted=True, evaluation_truth_used=False,
        frozen_owners_preserved=True, containment=audit, transforms=transforms,
        local_graph=bind(graph), initialization=p['initial'], worker_seconds=float(sum(costs)),
        worker_seconds_quantiles=np.quantile(costs, [0, .5, .95, 1]).tolist(),
        original_teacher=p['original_teacher'], original_partition=p['original_partition'],
        source=bind(Path(__file__)), layout_core=bind(Path(__file__).with_name('joint_cold_bh_core.py')),
        registration=bind(rp), qualification=bind(qualification), environment={k: metadata.version(k) for k in ['numpy', 'scipy', 'openTSNE', 'numba']},
        elapsed_seconds=time.monotonic()-start, completed_utc=now(), protected_roles_opened=False))
    print('JOINT FIT COMPLETE', panel, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
