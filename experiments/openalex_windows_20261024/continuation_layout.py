"""Cheap fixed-Potts-window screen for source-neighborhood continuation."""
from .common import *
from .affinity_continuation import task, schedule
import multiprocessing as mp
import numpy as np
import time
import sys


def run(arm):
    start = time.monotonic()
    rp = ROOT/'registrations/round35-v1.json'
    reg = read(rp)
    assert arm in reg['arms']
    qp = ROOT/'reports/round35-continuation-qualification-v1.json'
    q = read(qp)
    assert q['status'] == 'passed' and q['core'] == bind(Path(__file__).with_name('affinity_continuation.py'))
    partition = reg['partition']
    pf = ROOT/'partitions'/partition/'partition.json'
    p = read(pf)
    graph = ROOT/'data/local-graphs'/partition/'complete.json'
    g = read(graph)
    assert g['status'] == 'complete' and g['partition'] == bind(pf)
    parent_file = read(p['parent']['path'])['coordinates']['path']
    name = partition+'-continuation_'+arm+'-s42'
    out = ROOT/'fits'/name
    out.mkdir()
    jobs = [(f['path'], parent_file, arm, 42+i) for i, f in enumerate(g['files'])]
    shape = np.load(parent_file, mmap_mode='r').shape
    local = np.zeros(shape, np.float32)
    touched = np.zeros(shape[0], bool)
    costs, traces = [], []
    with mp.get_context('spawn').Pool(4) as pool:
        for i, (rows, points, seconds, trace) in enumerate(pool.imap_unordered(task, jobs, chunksize=1)):
            assert not touched[rows].any()
            touched[rows], local[rows] = True, points
            costs.append(seconds)
            traces.append(dict(first_row=int(rows[0]), rows=len(rows), stages=trace))
            if i % 8 == 0:
                print('CONTINUATION FIT', arm, i+1, len(jobs), time.monotonic()-start, flush=True)
    assert touched.all()
    from .train import pack
    owner = np.load(p['owner']['path'])
    world, transforms = pack(local, p, owner)
    np.save(out/'local.f32.npy', local)
    np.save(out/'coordinates.f64.npy', world)
    control_equal = None
    if arm == 'fixed15':
        original = read(ROOT/'fits'/(partition+'-tsne15_heavy-s42')/'fit.json')
        np.testing.assert_array_equal(local, np.load(original['local']['path']))
        np.testing.assert_array_equal(world, np.load(original['coordinates']['path']))
        control_equal = True
    import importlib.metadata as metadata
    write(out/'fit.json', dict(status='complete', name=name, partition=bind(pf),
        coordinates=bind(out/'coordinates.f64.npy'), local=bind(out/'local.f32.npy'),
        engine='affinity_continuation_'+arm, seed=42, local_graph=bind(graph), tsne_updates=1000,
        broad_affinity_weights=schedule(arm), optimizer_state_preserved_across_blocks=True,
        fixed15_control_replays_existing_teacher_bitwise=control_equal,
        frozen_owner_contract='Same Potts source owners and rectangles in every arm; isotropic packing and all original bounds verified.',
        transforms=transforms, parameters=int(np.prod(shape)), trace=traces,
        worker_seconds=float(sum(costs)), elapsed_seconds=time.monotonic()-start,
        source=bind(Path(__file__)), core=bind(Path(__file__).with_name('affinity_continuation.py')),
        qualification=bind(qp), registration=bind(rp),
        environment={k: metadata.version(k) for k in ['numpy', 'scipy', 'openTSNE', 'numba']}, completed_utc=now()))
    print('CONTINUATION FIT COMPLETE', arm, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
