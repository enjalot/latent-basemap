"""Fit only newly split actual2M children and preserve all ancestor tiles."""
from .common import *
from .joint_cold_bh_core import task
from .scale_geometry import Rectangles
import multiprocessing as mp
import numpy as np
import time


def run(arm):
    start = time.monotonic()
    rp = ROOT/'registrations/round45-v1.json'
    reg = read(rp)
    assert arm in reg['partitions']
    selected = read(ROOT/'registrations/round45-cost-admission-v1.json')
    assert selected['launch_fits']
    qualification = ROOT/'reports/round44-cold-bh-qualification-v1.json'
    q = read(qualification)
    assert q['status'] == 'passed' and q['core'] == bind(Path(__file__).with_name('joint_cold_bh_core.py'))
    pf = Path(reg['partitions'][arm]['path'])
    assert bind(pf) == reg['partitions'][arm]
    p = read(pf)
    pp = ROOT/'fits'/reg['parent']/'fit.json'
    parent = read(pp)
    owner = np.load(p['owner']['path'])
    ancestor = np.load(p['ancestor']['path'])
    counts = np.bincount(ancestor)
    unchanged = counts[ancestor[owner]] == 1
    local = np.array(np.load(parent['local']['path']), copy=True)
    oldworld = np.load(parent['coordinates']['path'])
    graph_path = ROOT/'data/local-graphs'/p['name']/'complete.json'
    graph = read(graph_path)
    assert graph['status'] == 'complete' and graph['partition'] == bind(pf)
    jobs = [(b['path'], parent['coordinates']['path'], 'tsne15_heavy', 10042+i)
            for i, b in enumerate(graph['files']) if counts[ancestor[i]] > 1]
    resources=read(ROOT/'registrations/round45-tail-resource-recovery-v2.json')
    assert arm=='tail50' and resources['workers']==16 and resources['seconds']==1800
    name = reg['names'][arm]
    out = ROOT/'fits'/name
    out.mkdir()
    (out/'leaves').mkdir()
    touched = np.zeros(len(owner), bool)
    costs = []
    with mp.get_context('spawn').Pool(16) as pool:
        for i, (rows, points, seconds) in enumerate(pool.imap_unordered(task, jobs, chunksize=1)):
            assert not touched[rows].any()
            touched[rows] = True
            local[rows] = points
            costs.append(seconds)
            cell = int(owner[rows[0]])
            assert (owner[rows] == cell).all()
            np.savez(out/'leaves'/f'cell{cell:04d}.npz', rows=rows, coordinates=points)
            write(out/'progress.json',dict(completed=i+1,total=len(jobs),worker_seconds=float(sum(costs)),elapsed_seconds=time.monotonic()-start,updated_utc=now()))
            if i % 16 == 0:
                print('SCALE CHILD FIT', i+1, len(jobs), time.monotonic()-start, flush=True)
    np.testing.assert_array_equal(touched, ~unchanged)
    from .train import pack
    world, transforms = pack(local, p, owner)
    world = world.astype(np.float32)
    np.testing.assert_array_equal(world[unchanged], oldworld[unchanged])
    coarse_path = pf.parent/'coarse-parent.json'
    coarse = read(coarse_path)
    child_base = np.load(coarse['roles']['train_2m']['coordinates']['path'])
    audit = Rectangles(p).audit(child_base, world)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    original_partition = read(parent['partition']['path'])
    original_coarse = read(parent['coarse_parent']['path'])
    original_base = np.load(original_coarse['roles']['train_2m']['coordinates']['path'])
    original_audit = Rectangles(original_partition).audit(original_base, world)
    assert original_audit['finite'] and original_audit['ownership_violations'] == original_audit['outside_original_bounds'] == 0
    np.testing.assert_array_equal(ancestor[owner], np.load(original_partition['owner']['path']))
    np.save(out/'local.f32.npy', local)
    np.save(out/'coordinates.f32.npy', world)
    import importlib.metadata as metadata
    write(out/'fit.json', dict(status='complete', name=name, parent=bind(pp), partition=bind(pf),
        coordinates=bind(out/'coordinates.f32.npy'), local=bind(out/'local.f32.npy'),
        coarse_parent=bind(coarse_path), engine='tsne15_heavy_bh', seed=42, negative_gradient_method='bh', theta=.5,
        unchanged_rows=int(unchanged.sum()), refitted_rows=int(touched.sum()), new_child_fits=len(jobs),
        unsplit_parent_coordinates_bitwise=True, all_original_coarse_owners_preserved=True,
        containment=audit, original_parent_containment=original_audit, training_rows=2000000, dimension=2,
        selection_roles=['train_2m'], transforms=transforms, local_graph=bind(graph_path),
        worker_seconds=float(sum(costs)), workers=16, resource_recovery=bind(ROOT/'registrations/round45-tail-resource-recovery-v2.json'), elapsed_seconds=time.monotonic()-start,
        source=bind(Path(__file__)), engine_source=bind(Path(__file__).with_name('joint_cold_bh_core.py')),
        registration=bind(rp), qualification=bind(qualification), cost_admission=bind(ROOT/'registrations/round45-cost-admission-v1.json'), environment={k: metadata.version(k) for k in ['numpy', 'scipy', 'openTSNE', 'numba']},
        completed_utc=now()))
    print('SCALE CHILDREN COMPLETE', name, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    import sys
    run(sys.argv[1])
