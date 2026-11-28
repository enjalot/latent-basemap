"""Fit references with every query removed from affinities and repulsion."""
from .common import *
from .joint_bh_core import initial_coordinates,layout
import numpy as np
import multiprocessing as mp
import time


def task(args):
    path,initial_path,transform,population,n,seed=args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start=time.monotonic();g=np.load(path);rows=g['rows'];neighbor=g['indices']
        retained=rows<n;kept=rows[retained];mapping=np.full(len(rows),-1,np.int32);mapping[retained]=np.arange(retained.sum())
        old=neighbor[retained];valid=retained[old];assert (valid.sum(axis=1)>=16).all()
        positions=np.argsort(~valid,axis=1,kind='stable')[:,:16]
        filtered=mapping[np.take_along_axis(old,positions,axis=1)]
        np.testing.assert_array_equal(filtered[:,0],np.arange(len(kept)))
        assert (filtered>=0).all() and not (filtered[:,1:]==np.arange(len(kept))[:,None]).any()
        queries=rows[~retained];near=neighbor[~retained];allowed=retained[near];assert (allowed.sum(axis=1)>=15).all()
        qpos=np.argsort(~allowed,axis=1,kind='stable')[:,:15];qsource=rows[np.take_along_axis(near,qpos,axis=1)]
        assert (qsource<n).all()
        world=np.asarray(np.load(initial_path,mmap_mode='r')[kept],np.float64)
        init,factor=initial_coordinates(world,transform,population,'density')
        value=layout(init,filtered,seed)
        return kept,value,queries,qsource,time.monotonic()-start,factor


def run():
    start=time.monotonic();rp=ROOT/'registrations/round61-v1.json';reg=read(rp);pf=Path(reg['partition']['path'])
    assert bind(pf)==reg['partition'];p=read(pf);n=p['reference_count'];assert n==8000000
    graph=Path(reg['graph']['path']);assert bind(graph)==reg['graph'];g=read(graph)
    assert g['partition']==bind(pf)
    qualification=ROOT/'reports/round43-bh-qualification-v1.json';q=read(qualification)
    assert q['status']=='passed' and q['core']==bind(Path(__file__).with_name('joint_bh_core.py'))
    original=read(p['original_teacher']['path']);assert bind(p['original_teacher']['path'])==p['original_teacher']
    op=read(original['partition']['path']);populations=np.bincount(np.load(op['owner']['path']));transforms={int(t['owner']):t for t in original['transforms']}
    initial_path=p['initial']['path'];assert bind(initial_path)==p['initial'];initial=np.load(initial_path,mmap_mode='r')
    owner=np.load(p['owner']['path']);out=ROOT/'fits'/reg['name'];out.mkdir();(out/'leaves').mkdir()
    local=np.empty((n,2),np.float32);source=np.empty((4096,15),np.int32);seen=np.zeros(n,bool);qseen=np.zeros(4096,bool);tasks=[]
    for i,f in enumerate(g['files']):
        assert bind(f['path'])==f;cell=int(Path(f['path']).stem.removeprefix('leaf'))
        tasks.append((f['path'],initial_path,transforms[cell],int(populations[cell]),n,42+i))
    costs=[]
    with mp.get_context('spawn').Pool(reg['workers']) as pool:
        for i,(rows,value,queries,qsource,seconds,factor) in enumerate(pool.imap_unordered(task,tasks,chunksize=1)):
            assert not seen[rows].any() and not qseen[queries-n].any();seen[rows]=True;qseen[queries-n]=True
            local[rows]=value;source[queries-n]=qsource;costs.append(seconds)
            np.savez(out/'leaves'/f'firstrow{int(rows[0]):08d}.npz',rows=rows,coordinates=value)
            write(out/'progress.json',dict(completed=i+1,total=len(tasks),elapsed_seconds=time.monotonic()-start,worker_seconds=sum(costs),updated_utc=now()))
            if i%32==0:print('REFERENCE ONLY',i+1,len(tasks),time.monotonic()-start,flush=True)
    assert seen.all() and qseen.all()
    from .train import pack
    from .scale_geometry import Rectangles
    world,packed=pack(local,p,owner[:n]);audit=Rectangles(p).audit(initial[:n],world)
    assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    assert np.all(owner[source]==owner[n:,None])
    for filename,value in [('coordinates.f64.npy',world),('local.f32.npy',local),('query_source15.i32.npy',source)]:np.save(out/filename,value)
    write(out/'fit.json',dict(status='complete',name=reg['name'],partition=bind(pf),coordinates=bind(out/'coordinates.f64.npy'),local=bind(out/'local.f32.npy'),query_source15=bind(out/'query_source15.i32.npy'),
        reference_count=n,reference_role='proj_8m',query_count=4096,panel='projection-8000000',fitted_rows=n,query_interactions=False,all_evaluated_queries_fitted=False,query_rows_in_affinities=0,query_rows_in_repulsion=0,
        mode='References fitted; development queries excluded from optimization and independently inserted later.',dimension=2,tsne_updates=250,initialization=p['initial'],initial_query_rows_excluded=True,
        transforms=packed,containment=audit,worker_seconds=sum(costs),elapsed_seconds=time.monotonic()-start,qualification=bind(qualification),registration=bind(rp),source=bind(Path(__file__)),core=bind(Path(__file__).with_name('joint_bh_core.py')),completed_utc=now()))
    print('REFERENCE ONLY COMPLETE',time.monotonic()-start,flush=True)

if __name__=='__main__':run()
