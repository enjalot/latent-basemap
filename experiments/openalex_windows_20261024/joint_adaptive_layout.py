"""Matched extra updates with and without source-coverage-gated child windows."""
from .common import *
from .joint_adaptive_core import task
import numpy as np
import multiprocessing as mp
import sys
import time


def run(panel, arm, workers):
    start=time.monotonic();workers=int(workers)
    rp=ROOT/'registrations/round46-v1.json';reg=read(rp)
    assert arm in ('coarse','refined') and workers==reg['workers'][panel]
    parent_path=ROOT/'fits'/reg['parents'][panel]/'fit.json';parent=read(parent_path)
    oldp=read(parent['partition']['path'])
    pf=ROOT/'partitions'/reg['partitions'][panel]/'partition.json';newp=read(pf)
    gp=ROOT/'data/local-graphs'/reg['partitions'][panel]/'complete.json';g=read(gp)
    assert g['partition']==bind(pf) and newp['parent_fit']==bind(parent_path)
    assert g['exact15_inherited_prefix'] and g['all_original_ancestor_owners_replayed']
    p=newp if arm=='refined' else oldp
    partition=bind(pf) if arm=='refined' else parent['partition']
    owner=np.load(p['owner']['path']);oldowner=np.load(oldp['owner']['path'])
    oldworld=np.load(parent['coordinates']['path']);local=np.load(parent['local']['path'])
    touched=np.zeros(len(local),bool); costs=[]
    name=reg['fit_names'][panel][arm];out=ROOT/'fits'/name;out.mkdir();(out/'leaves').mkdir()
    tasks=[(v['graph']['path'],parent['local']['path'],v['factor'],v['seed'],reg['updates']) for v in g['tasks'] if v['arm']==arm]
    with mp.get_context('spawn').Pool(workers) as pool:
        for i,(rows,values,seconds) in enumerate(pool.imap_unordered(task,tasks,chunksize=1)):
            assert not touched[rows].any() and len(np.unique(owner[rows]))==1
            local[rows]=values;touched[rows]=True;costs.append(seconds)
            np.savez(out/'leaves'/f'firstrow{int(rows[0]):08d}.npz',rows=rows,coordinates=values)
            write(out/'progress.json',dict(completed=i+1,total=len(tasks),worker_seconds=sum(costs),
                elapsed_seconds=time.monotonic()-start,updated_utc=now()))
    np.testing.assert_array_equal(touched,np.isin(oldowner,g['selected_parents']))
    from .train import pack
    world,transforms=pack(local,p,owner);world[~touched]=oldworld[~touched]
    from .scale_geometry import Rectangles
    oldaudit=Rectangles(oldp).audit(oldworld,world)
    assert oldaudit['finite'] and oldaudit['ownership_violations']==oldaudit['outside_original_bounds']==0
    routed=Rectangles(p).route(world)[0]
    assert not routed[:,0].any() and np.array_equal(routed[:,1],owner)
    np.testing.assert_array_equal(world[~touched],oldworld[~touched])
    np.save(out/'local.f32.npy',local);np.save(out/'coordinates.f64.npy',world)
    write(out/'fit.json',dict(status='complete',name=name,partition=partition,coordinates=bind(out/'coordinates.f64.npy'),
        local=bind(out/'local.f32.npy'),engine='coverage_gated_joint_bh_continuation',tsne_updates=reg['updates'],
        inherited_updates=250,dimension=2,arm=arm,fitted_rows=len(world),reference_count=parent['reference_count'],
        query_count=4096,query_offset=parent['reference_count'],reference_role=parent['reference_role'],panel=panel,
        mode='Joint transductive reference/query relayout; not independent unseen insertion',
        query_interactions=True,all_evaluated_queries_fitted=True,evaluation_truth_used=False,
        parent_fit=bind(parent_path),selected_parents=g['selected_parents'],updated_rows=int(touched.sum()),
        original_ancestor_owners_preserved=True,unsplit_coordinates_bitwise_unchanged=True,containment=oldaudit,
        transforms=transforms,local_graph=bind(gp),worker_seconds=float(sum(costs)),source=bind(Path(__file__)),
        core=bind(Path(__file__).with_name('joint_adaptive_core.py')),registration=bind(rp),
        elapsed_seconds=time.monotonic()-start,completed_utc=now(),protected_roles_opened=False))
    print('ADAPTIVE JOINT FIT',panel,arm,len(tasks),sum(costs),flush=True)


if __name__=='__main__':run(*sys.argv[1:])
