"""Conditional t-SNE insertion with fixed training-only per-owner repulsive fields."""
from .common import *
from .scale_geometry import Rectangles
from .scale_place import pair_sum
import numpy as np
import multiprocessing as mp
import sys
import time


def make_reference(tc,scale,center,dof=.7):
    from scipy.sparse import csr_matrix
    from openTSNE import TSNEEmbedding,affinity
    local=(np.asarray(tc,np.float64)-center)/scale
    ref=TSNEEmbedding(local,affinity.PrecomputedAffinities(csr_matrix((len(local),len(local))),normalize=False),
        dof=dof,negative_gradient_method='fft',n_jobs=1)
    ref.prepare_interpolation_grid(padding=.25)
    offset=np.asarray(tc[0],np.float64)-np.asarray(ref[0])*scale
    np.testing.assert_allclose(np.asarray(ref)*scale+offset,tc,atol=2e-12,rtol=2e-12)
    return ref,offset


def conditional(ref,anchors,mask,k,exaggeration,steps=256):
    from scipy.sparse import csr_matrix
    from openTSNE import PartialTSNEEmbedding
    chosen=mask&(np.cumsum(mask,axis=1)<=k);weight=chosen.astype(np.float64)
    sums=pair_sum(weight);assert (sums>0).all();weight/=sums[:,None]
    initial=pair_sum(np.asarray(ref)[anchors]*weight[:,:,None])
    ii=np.broadcast_to(np.arange(len(anchors))[:,None],anchors.shape)
    positive=csr_matrix((weight[chosen],(ii[chosen],anchors[chosen])),shape=(len(anchors),len(ref)))
    model=PartialTSNEEmbedding(initial,ref,positive,dof=.7,negative_gradient_method='fft',n_jobs=1,
        learning_rate=.1,max_grad_norm=.25,max_step_norm=None)
    return np.asarray(model.optimize(steps,exaggeration=exaggeration,momentum=.8),np.float64)


def task(args):
    name,role,first,count,cell,k,exaggeration=args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start=time.monotonic();manifest=read(ROOT/'data/scale2m/manifest.json');fit=read(ROOT/'fits'/name/'fit.json')
        p=read(fit['partition']['path']);geo=Rectangles(p);parent=manifest['parents'][str(p['dimension'])]
        if 'coarse_parent' in fit:
            coarse=read(fit['coarse_parent']['path']);parent={'receipt':fit['coarse_parent'],'roles':{r:v['coordinates'] for r,v in coarse['roles'].items()}}
        owner=np.load(p['owner']['path'],mmap_mode='r');rows=np.flatnonzero(owner==cell)
        tc=np.load(fit['coordinates']['path'],mmap_mode='r')[rows]
        base=np.load(parent['roles'][role]['path'],mmap_mode='r')[first:first+count]
        qo,lo,hi=geo.route(base);take=np.flatnonzero((qo[:,0]==0)&(qo[:,1]==cell))
        if not len(take):return take,np.empty((0,2),np.float32),dict(fallback=0,retained=0.,seconds=time.monotonic()-start)
        aa=np.load(manifest['anchors'][role]['neighbors']['path'],mmap_mode='r')[first+take]
        mask=owner[aa]==cell;active=mask.any(axis=1)
        result=np.array(base[take],copy=True)
        if active.any():
            transform=fit['transforms'][cell];assert transform['owner']==cell
            ref,offset=make_reference(tc,transform['scale'],np.array(transform['world_center']))
            local_ids=np.searchsorted(rows,aa[active]);local_ids=np.minimum(local_ids,len(rows)-1)
            local_ids=np.where(mask[active],local_ids,0)
            fitted=conditional(ref,local_ids,mask[active],k,exaggeration)
            world=fitted*transform['scale']+offset
            world=np.maximum(lo[take[active]],np.minimum(hi[take[active]],world)).astype(np.float32)
            result[active]=world
            # Per-owner fixed fields must not couple requests through batch size/order.
            witnesses=np.unique([0,len(fitted)//2,len(fitted)-1]);permuted=witnesses[::-1]
            w=conditional(ref,local_ids[permuted],mask[active][permuted],k,exaggeration)
            np.testing.assert_array_equal(w,fitted[permuted])
            for wi in witnesses:
                single=conditional(ref,local_ids[wi:wi+1],mask[active][wi:wi+1],k,exaggeration)
                np.testing.assert_array_equal(single[0],fitted[wi])
        return take,result,dict(fallback=int((~active).sum()),retained=float(mask.sum()/15),
            seconds=time.monotonic()-start,query_rows=len(take),cell=int(cell))


def qualify():
    from scipy.sparse import csr_matrix
    from openTSNE import TSNEEmbedding,affinity
    # The reference field contains no query points. Reordering/single requests
    # must produce identical coordinates, not merely close retrieval scores.
    rng=np.random.default_rng(20261024);tc=rng.normal(size=(1024,2)).astype(np.float32)
    ref,offset=make_reference(tc,.1,np.array([.2,-.3]));before=np.asarray(ref).copy()
    aa=np.stack([rng.choice(1024,15,replace=False) for _ in range(13)])
    mask=np.ones_like(aa,bool);mask[::2,8:]=False
    a=conditional(ref,aa,mask,15,1.,32);permutation=np.arange(12,-1,-1)
    np.testing.assert_array_equal(conditional(ref,aa[permutation],mask[permutation],15,1.,32),a[permutation])
    for i in [0,6,12]:np.testing.assert_array_equal(conditional(ref,aa[i:i+1],mask[i:i+1],15,1.,32)[0],a[i])
    np.testing.assert_array_equal(ref,before)
    write(ROOT/'reports/partial-insertion-qualification-v1.json',dict(status='passed',
        fixed_training_field_unchanged=True,independent_requests_bitwise=True,source=bind(Path(__file__)),completed_utc=now()))
    print('PARTIAL INSERTION QUALIFIED',flush=True)


def run(name,method,role,first='0',count='4096'):
    start=time.monotonic();first=int(first);count=int(count)
    regp=ROOT/'registrations/actual2m-partial-insertion-v1.json';reg=read(regp);params=reg['methods'][method]
    assert read(ROOT/'reports/partial-insertion-qualification-v1.json')['status']=='passed'
    assert role in ('dev_queries','ref_heldout','proj_8m')
    fp=ROOT/'fits'/name/'fit.json';fit=read(fp);p=read(fit['partition']['path']);assert fit['training_rows']==2000000
    manifest=read(ROOT/'data/scale2m/manifest.json');parent=manifest['parents'][str(p['dimension'])]
    if 'coarse_parent' in fit:
        coarse=read(fit['coarse_parent']['path']);parent={'receipt':fit['coarse_parent'],'roles':{r:v['coordinates'] for r,v in coarse['roles'].items()}}
    base=np.load(parent['roles'][role]['path'],mmap_mode='r')[first:first+count];assert len(base)==count
    geo=Rectangles(p);qo,lo,hi=geo.route(base)
    cells=np.unique(qo[qo[:,0]==0,1]);out=ROOT/'placements'/name/method;out.mkdir(parents=True,exist_ok=True)
    path=out/f'{role}.{first:08d}-{count}.npy';assert not path.exists()
    values=np.lib.format.open_memmap(path,mode='w+',dtype='<f4',shape=base.shape);values[:]=base
    tasks=[(name,role,first,count,int(cell),params['k'],params['exaggeration']) for cell in cells]
    cost=[];fallback=int((qo[:,0]!=0).sum());coverage=0.;touched=np.zeros(count,bool)
    with mp.get_context('spawn').Pool(4) as pool:
        for i,(rows,value,detail) in enumerate(pool.imap_unordered(task,tasks,chunksize=1)):
            assert not touched[rows].any();touched[rows]=True;values[rows]=value
            fallback+=detail['fallback'];coverage+=detail['retained'];cost.append(detail)
            if i%16==0:print('conditional insertion',name,method,role,i+1,len(tasks),flush=True)
    assert touched[qo[:,0]==0].all();values.flush();audit=geo.audit(base,values)
    assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    np.testing.assert_array_equal(np.load(path,mmap_mode='r'),values)
    write(path.with_suffix('.json'),dict(status='complete',fit=bind(fp),partition=fit['partition'],role=role,first=first,
        rows=count,method=method,coordinates=bind(path),parent_coordinates=parent['roles'][role],
        anchors=manifest['anchors'][role]['neighbors'],containment=audit,bitwise_independent_requests=True,
        independent_request_witnesses='three single and permuted active requests in every populated owner',
        identity_fallback_rows=fallback,retained_source_anchor_fraction=coverage/count,training_only_support=True,
        query_interactions=False,approximation='openTSNE FFT fixed reference field;256steps lr.1 momentum.8 max_grad_norm.25; final rectangle clipping',
        parameters=params,worker_details=cost,elapsed_seconds=time.monotonic()-start,source=bind(Path(__file__)),
        registration=bind(regp),completed_utc=now()))
    print('PARTIAL PLACEMENT COMPLETE',name,method,role,count,time.monotonic()-start,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='qualify':qualify()
    else:run(*sys.argv[1:])
