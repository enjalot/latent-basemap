"""Checkpointed 3D support charts with a separately qualified dimensional adapter."""
from .common import *
from .reference_core import cold_layout
import multiprocessing as mp
import numpy as np
import time
import sys


def task(args):
    path,initial,seed=args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start=time.monotonic()
        with np.load(path) as a:rows=a['rows'];neighbors=a['indices'][:,:16]
        world=np.asarray(np.load(initial,mmap_mode='r')[rows],np.float64)
        value=cold_layout(world,neighbors,seed)
        return int(Path(path).stem.removeprefix('leaf')),rows,value,time.monotonic()-start


def run(partition):
    start=time.monotonic();pf=ROOT/'partitions'/partition/'partition.json';p=read(pf)
    ctpath=pf.parent/'coarse-training.json';ct=read(ctpath);assert ct['partition']==bind(pf)
    initial=ct['coordinates'];assert bind(initial['path'])==initial
    gp=ROOT/'data/local-graphs'/partition/'complete.json';g=read(gp)
    assert g['status']=='complete' and g['partition']==bind(pf)
    qp=ROOT/'reports/support-voxel-qualification-v1.json';q=read(qp)
    assert q['status']=='passed' and q['core']==bind(Path(__file__).with_name('reference_core.py'))
    m=p['training_rows'];name=partition+'-cold1000-s42';out=ROOT/'fits'/name;out.mkdir(exist_ok=True)
    assert not (out/'fit.json').exists();cp=out/'checkpoints';cp.mkdir(exist_ok=True)
    rp=ROOT/'registrations'/(name+'.json')
    immutable(rp,dict(parent=ct['corrected_parent'],partition=bind(pf),graph=bind(gp),initial=initial,
        optimizer='Qualified cold heavy-tail tSNE:250exaggerated+750ordinary updates, dof.7,BHtheta.5',
        seed=42,workers=8,qualification=bind(qp),core=q['core'],
        global_registration=bind(ROOT/'registrations/support-voxels-v1.json')))
    immutable(cp/'contract.json',dict(registration=bind(rp),source=bind(Path(__file__))))
    assert p['dimension']==3
    local=np.empty((m,3),np.float32);seen=np.zeros(m,bool);cost=[];pending=[];restored=0
    for i,b in enumerate(g['files']):
        assert bind(b['path'])==b;cell=int(Path(b['path']).stem.removeprefix('leaf'))
        receipt=cp/f'leaf{cell:04d}.json'
        if receipt.exists():
            r=read(receipt);assert r['contract']==bind(cp/'contract.json');assert bind(r['arrays']['path'])==r['arrays']
            with np.load(r['arrays']['path']) as a:rows=a['rows'];value=a['value']
            assert not seen[rows].any();seen[rows]=True;local[rows]=value;cost.append(r['seconds']);restored+=1
        else:pending.append((b['path'],initial['path'],42+i))
    with mp.get_context('spawn').Pool(8) as pool:
        for cell,rows,value,seconds in pool.imap_unordered(task,pending,chunksize=1):
            assert not seen[rows].any();seen[rows]=True;local[rows]=value;cost.append(seconds)
            path=cp/f'leaf{cell:04d}.npz';tmp=path.with_suffix('.tmp.npz');np.savez(tmp,rows=rows,value=value);os.replace(tmp,path)
            write(path.with_suffix('.json'),dict(arrays=bind(path),seconds=seconds,contract=bind(cp/'contract.json')))
            write(out/'progress.json',dict(completed=len(cost),total=len(g['files']),elapsed_seconds=time.monotonic()-start,restored=restored))
            if len(cost)%32==1:print('SUPPORT COLD',name,len(cost),len(g['files']),time.monotonic()-start,flush=True)
    assert seen.all()
    from experiments.openalex_windows_20261024.train import pack
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    owner=np.load(p['owner']['path']);world,transforms=pack(local,p,owner)
    audit=Rectangles(p).audit(np.load(initial['path']),world)
    assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    for filename,arr in [('coordinates.f64.npy',world),('local.f32.npy',local),('query_source15.i32.npy',np.empty((0,15),np.int32))]:np.save(out/filename,arr)
    write(out/'fit.json',dict(status='complete',name=name,partition=bind(pf),coordinates=bind(out/'coordinates.f64.npy'),
        local=bind(out/'local.f32.npy'),query_source15=bind(out/'query_source15.i32.npy'),local_graph=bind(gp),
        coarse_training=bind(ctpath),training_rows=m,fitted_rows=m,reference_count=m,reference_role=f'train_{m//1000000}m',
        query_count=0,query_interactions=False,query_rows_in_affinities=0,query_rows_in_repulsion=0,all_evaluated_queries_fitted=False,
        condition='Training-only support; external references and queries will be inserted independently.',dimension=3,
        engine='qualified_cold1000_bh',seed=42,tsne_updates=1000,containment=audit,transforms=transforms,
        worker_seconds=sum(cost),worker_seconds_quantiles=np.quantile(cost,[0,.5,1]).tolist(),restored_leaves=restored,
        registration=bind(rp),qualification=bind(qp),core=q['core'],source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':run(sys.argv[1])
