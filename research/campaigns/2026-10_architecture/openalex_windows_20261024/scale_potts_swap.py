"""Graph-matching experiment orchestration with fixed coordinate-slot multisets."""
from .common import *
import numpy as np
import multiprocessing as mp
import time
import sys


def prepare_task(args):
    parent,cell=args
    from .slot_swap import topology
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start=time.monotonic();fit=read(ROOT/'fits'/parent/'fit.json');p=read(fit['partition']['path'])
        owner=np.load(p['owner']['path'],mmap_mode='r');rows=np.flatnonzero(owner==cell)
        z=np.load(fit['coordinates']['path'],mmap_mode='r')[rows]
        manifest=read(ROOT/'data/scale2m/manifest.json');knn=np.load(manifest['source_graph']['indices']['path'],mmap_mode='r')[rows,:15]
        position=np.full(len(owner),-1,np.int32);position[rows]=np.arange(len(rows));source=position[knn]
        bp,bi,bw,ip,ii,candidates,tied=topology(z,source)
        path=ROOT/'data/slot-swaps'/parent/f'leaf{cell:04d}.npz'
        np.savez(path,rows=rows.astype(np.int32),source=source,bptr=bp,bids=bi,bweights=bw,inptr=ip,incoming=ii,candidates=candidates)
        return dict(file=bind(path),rows=len(rows),cell=cell,map_cutoff_tie_rows=tied,elapsed_seconds=time.monotonic()-start)


def prepare():
    start=time.monotonic();reg=read(ROOT/'registrations/round42-v1.json');parent=reg['parent']
    assert read(ROOT/'reports/slot-swap-qualification-v1.json')['status']=='passed'
    fp=ROOT/'fits'/parent/'fit.json';fit=read(fp);p=read(fit['partition']['path'])
    out=ROOT/'data/slot-swaps'/parent;out.mkdir(parents=True)
    with mp.get_context('spawn').Pool(4) as pool:
        records=list(pool.imap_unordered(prepare_task,[(parent,i) for i in range(p['realized_leaves'])],chunksize=1))
    records.sort(key=lambda r:r['cell'])
    write(out/'complete.json',dict(status='complete',parent=bind(fp),partition=fit['partition'],files=records,
        source_graph=read(ROOT/'data/scale2m/manifest.json')['source_graph'],
        objective='Directed same-owner global-source15 edges overlapping fixed within-owner map15 slots; map cutoff ties receive fractional credit. Denominator remains15 per fitted point.',
        proposal='64 nearest fixed coordinate slots per owner; deterministic slot-index tie ordering affects proposals only',
        source=bind(Path(__file__)),core=bind(Path(__file__).with_name('slot_swap.py')),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('SWAP TOPOLOGY READY',parent,len(records),flush=True)


def fit_task(args):
    file,arm,dose,seed,cell=args
    from .slot_swap import optimize
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start=time.monotonic();g=np.load(file)
        permutation,before,after,accepted,zero=optimize(g['source'],g['inptr'],g['incoming'],g['bptr'],g['bids'],g['bweights'],g['candidates'],len(g['rows'])*dose,seed+31*cell,arm=='semantic')
        np.testing.assert_array_equal(np.sort(permutation),np.arange(len(permutation)))
        return g['rows'],permutation,dict(cell=cell,rows=len(permutation),proposals=len(permutation)*dose,
            source_score_before=before,source_score_after=after,positive_swaps=accepted,plateau_swaps=zero,
            changed_rows=int((permutation!=np.arange(len(permutation))).sum()),elapsed_seconds=time.monotonic()-start)


def run(arm,dose='32',seed='42'):
    start=time.monotonic();dose=int(dose);seed=int(seed);regp=ROOT/'registrations/round42-v1.json';reg=read(regp)
    assert arm == 'semantic' and dose == 512 and seed == 42;parent=reg['parent']
    gp=ROOT/'data/slot-swaps'/parent/'complete.json';graph=read(gp);assert graph['status']=='complete'
    assert bind(graph['core']['path'])==graph['core']
    fp=ROOT/'fits'/parent/'fit.json';fit=read(fp);p=read(fit['partition']['path'])
    owner=np.load(p['owner']['path']);permutation=np.arange(len(owner));touched=np.zeros(len(owner),bool);records=[]
    jobs=[(r['file']['path'],arm,dose,seed,r['cell']) for r in graph['files']]
    with mp.get_context('spawn').Pool(4) as pool:
        for rows,local,record in pool.imap_unordered(fit_task,jobs,chunksize=1):
            assert not touched[rows].any();touched[rows]=True;permutation[rows]=rows[local];records.append(record)
    assert touched.all();np.testing.assert_array_equal(np.sort(permutation),np.arange(len(owner)))
    np.testing.assert_array_equal(owner[permutation],owner)
    old=np.load(fit['coordinates']['path']);world=old[permutation]
    lo=np.load(p['lower']['path']);hi=np.load(p['upper']['path']);assert np.all((world>=lo[owner])&(world<hi[owner]))
    name=parent+f'-swap_{arm}-p{dose}-s{seed}';out=ROOT/'fits'/name;out.mkdir()
    np.save(out/'coordinates.f64.npy',world);np.save(out/'permutation.i32.npy',permutation.astype(np.int32))
    np.save(out/'local.f32.npy',np.load(fit['local']['path'])[permutation])
    records.sort(key=lambda r:r['cell']);before=sum(r['source_score_before'] for r in records)/(15*len(owner));after=sum(r['source_score_after'] for r in records)/(15*len(owner))
    from .scale_place_v2 import context
    _,_,_,_,geo,_,coarse_base,_,_=context(parent)
    audit=geo.audit(coarse_base,world)
    assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    extra={'coarse_parent':fit['coarse_parent']} if 'coarse_parent' in fit else {}
    write(out/'fit.json',dict(status='complete',name=name,parent=bind(fp),partition=fit['partition'],
        training_rows=2000000,dimension=p['dimension'],selection_roles=['train_2m'],scale_containment=audit,**extra,
        coordinates=bind(out/'coordinates.f64.npy'),local=bind(out/'local.f32.npy'),permutation=bind(out/'permutation.i32.npy'),
        engine='slot_swap_'+arm,proposals_per_point=dose,seed=seed,source_training_recall_before=before,source_training_recall_after=after,
        optimizer='Exact positive-gain two-point swaps;5%acceptance of zero-gain proposals. Inherited approximate training source15graph only; no development-query or training-probe truth optimization.',
        containment='Every original owner and coordinate-slot multiset is preserved exactly',coordinate_multiset_and_ownership_exact=True,
        topology=bind(gp),worker_details=records,changed_fraction=float((permutation!=np.arange(len(owner))).mean()),
        source=bind(Path(__file__)),core=graph['core'],registration=bind(regp),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('SLOT SWAP COMPLETE',name,before,after,time.monotonic()-start,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:run(*sys.argv[1:])
