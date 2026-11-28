"""Fit new adaptive children while retaining every unsplit parent bitwise."""
from .common import *
from .cpu_layout import task,VENDOR
import multiprocessing as mp
import numpy as np
import sys
import time


def run(partition,seed='42'):
    seed=int(seed);start=time.monotonic();regp=ROOT/'registrations/round14-v1.json';reg=read(regp)
    pf=ROOT/'partitions'/partition/'partition.json';p=read(pf);parent=read(p['parent']['path'])
    assert parent['name']==reg['parent']
    owner=np.load(p['owner']['path']);ancestor=np.load(p['ancestor']['path']);child_count=np.bincount(ancestor)
    local=np.array(np.load(parent['local']['path']),copy=True);oldworld=np.load(parent['coordinates']['path'])
    unchanged=child_count[ancestor[owner]]==1
    gp=ROOT/'data/local-graphs'/partition/'complete.json';graphs=read(gp)
    jobs=[]
    for i,graph in enumerate(graphs['files']):
        if child_count[ancestor[i]]>1:jobs.append((graph['path'],parent['coordinates']['path'],reg['engine'],seed+10000+i))
    vendor_sources=read(ROOT/'registrations/round2-v1.json')['vendor_sources']
    for rel,digest in vendor_sources.items():assert sha(VENDOR/rel)==digest
    name=partition+f'-children-s{seed}';out=ROOT/'fits'/name;out.mkdir();cost=[];touched=np.zeros(len(local),bool)
    with mp.get_context('spawn').Pool(4) as pool:
        for i,(rows,z,seconds) in enumerate(pool.imap_unordered(task,jobs,chunksize=1)):
            assert not touched[rows].any();local[rows]=z;touched[rows]=True;cost.append(seconds)
            if i%8==0:print('children fitted',partition,i+1,len(jobs),flush=True)
    np.testing.assert_array_equal(touched,~unchanged)
    from .train import pack
    world,transforms=pack(local,p,owner)
    np.testing.assert_array_equal(world[unchanged],oldworld[unchanged])
    pp=read(p['parent_partition']['path']);coarse=np.load(pp['owner']['path'])
    np.testing.assert_array_equal(ancestor[owner],coarse)
    plo,phi=np.load(pp['lower']['path']),np.load(pp['upper']['path'])
    assert np.all((world>=plo[coarse])&(world<phi[coarse]))
    for rel,digest in vendor_sources.items():assert sha(VENDOR/rel)==digest
    np.save(out/'local.f32.npy',local);np.save(out/'coordinates.f64.npy',world)
    write(out/'fit.json',dict(status='complete',name=name,parent=p['parent'],partition=bind(pf),
        coordinates=bind(out/'coordinates.f64.npy'),local=bind(out/'local.f32.npy'),engine=reg['engine'],seed=seed,
        unchanged_rows=int(unchanged.sum()),refitted_rows=int(touched.sum()),new_child_fits=len(jobs),
        unsplit_parent_coordinates_bitwise=True,all_original_coarse_owners_preserved=True,vendor_source_unchanged_before_after=True,
        transforms=transforms,local_graph=bind(gp),worker_seconds=float(sum(cost)),elapsed_seconds=time.monotonic()-start,
        source=bind(Path(__file__)),registration=bind(regp),completed_utc=now()))
    print('CHILD LAYOUT COMPLETE',name,time.monotonic()-start,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
