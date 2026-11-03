"""Independent insertion into frozen, training-only 2M rectangular layouts."""
from .common import *
from .scale_geometry import Rectangles
import numpy as np
import sys
import time


def context(name):
    manifest=read(ROOT/'data/scale2m/manifest.json')
    fp=ROOT/'fits'/name/'fit.json';fit=read(fp);assert fit['training_rows']==2000000
    assert bind(fit['coordinates']['path'])==fit['coordinates']
    p=read(fit['partition']['path']);geo=Rectangles(p)
    parent=manifest['parents'][str(p['dimension'])]
    if 'coarse_parent' in fit:
        coarse=read(fit['coarse_parent']['path']);parent={'receipt':fit['coarse_parent'],'roles':{r:v['coordinates'] for r,v in coarse['roles'].items()}}
    base=np.load(parent['roles']['train_2m']['path'],mmap_mode='r')
    tc=np.load(fit['coordinates']['path'],mmap_mode='r')
    owner=geo.route(base)[0]
    return manifest,fp,fit,p,geo,parent,base,tc,owner


def pair_sum(x):
    width=x.shape[1];padded=1<<(width-1).bit_length()
    if padded!=width:
        x=np.concatenate((x,np.zeros((len(x),padded-width,*x.shape[2:]),x.dtype)),axis=1)
    while x.shape[1]>1:x=x[:,::2]+x[:,1::2]
    return x[:,0]


def anchor_mean(base,anchors,tc,train_owner,geo,k):
    qo,lo,hi=geo.route(base)
    mask=np.all(train_owner[anchors]==qo[:,None,:],axis=2)
    chosen=mask&(np.cumsum(mask,axis=1)<=k)
    weight=chosen.astype(np.float64)
    coord=pair_sum(np.asarray(tc[anchors],np.float64)*weight[:,:,None])/pair_sum(weight).clip(1)[:,None]
    active=chosen.any(axis=1);coord=np.where(active[:,None],coord,base).astype(np.float32)
    assert np.all((coord>=lo)&(coord<=hi))
    return coord,dict(identity_fallback_rows=int((~active).sum()),retained_source_anchor_fraction=float(mask.mean()))


def run(name,method,role,first='0',count='4096'):
    start=time.monotonic();first=int(first);count=int(count)
    regp=ROOT/'registrations/actual2m-voxel-f32-support-placement-v1.json';reg=read(regp)
    assert name in reg['teachers'] and method == 'world_bce256_f32' and role in ('dev_queries','ref_heldout','proj_8m')
    manifest,fp,fit,p,geo,parent,base,tc,owner=context(name)
    rb=np.load(parent['roles'][role]['path'],mmap_mode='r')
    ar=manifest['anchors'][role]['neighbors'];assert bind(ar['path'])==ar
    anchors=np.load(ar['path'],mmap_mode='r');assert first+count<=len(rb)
    from experiments.tile_zoom_round2_20261022.score import load_ids
    ids=load_ids('openalex-denseon',role)
    out=ROOT/'placements'/name/method;out.mkdir(parents=True,exist_ok=True)
    path=out/f'{role}.{first:08d}-{count}.npy';assert not path.exists()
    values=np.lib.format.open_memmap(path,mode='w+',dtype='<f4',shape=(count,p['dimension']))
    teacher_export=np.asarray(tc,np.float32)
    export_error=float(np.max(np.abs(np.asarray(tc,np.float64)-teacher_export.astype(np.float64))))
    target_audit=geo.audit(base,teacher_export)
    assert target_audit['finite'] and target_audit['ownership_violations']==target_audit['outside_original_bounds']==0
    if method.startswith('mean'):
        k=int(method[4:]);batch=8192
        def insert(b,i,a):return anchor_mean(b,a,tc,owner,geo,k)
    else:
        assert method=='world_bce256_f32'
        from .prepare import setup
        setup()
        from experiments.tile_zoom_round2_20261022.graph_insert import GraphInsertion
        from experiments.tile_zoom_round2_20261022.insertion import CachedInsertion
        cache=GraphInsertion(base,teacher_export,{},0,geometry=geo);batch=1024
        def insert(b,i,a):return cache.insert(b,i,a,256)
    fallback=0;coverage=0.;t=time.monotonic()
    for offset in range(0,count,batch):
        stop=min(offset+batch,count);take=slice(first+offset,first+stop)
        value,detail=insert(rb[take],ids[take],anchors[take]);values[offset:stop]=value
        if method=='world_bce256_f32' and offset==0:
            canonical=CachedInsertion(base,teacher_export,{},0,geometry=geo)
            expected,edetail=canonical.insert(rb[take],ids[take],anchors[take],256)
            np.testing.assert_array_equal(expected,value);assert edetail==detail
            del canonical
        fallback+=detail['identity_fallback_rows'];coverage+=detail['retained_source_anchor_fraction']*(stop-offset)
        if offset%262144==0:print('scale insertion',name,method,role,first+offset,first+count,flush=True)
    values.flush();insertion_seconds=time.monotonic()-t
    # Single-record and permuted requests must reproduce the same result exactly.
    witness=np.unique([0,count//2,count-1]);rows=first+witness
    perm,_=insert(rb[rows],ids[rows],anchors[rows]);np.testing.assert_array_equal(perm,values[witness])
    for ix in witness:
        r=first+ix;single,_=insert(rb[r:r+1],ids[r:r+1],anchors[r:r+1])
        np.testing.assert_array_equal(single[0],values[ix])
    audit=geo.audit(rb[first:first+count],values)
    assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    np.testing.assert_array_equal(np.load(path,mmap_mode='r'),values)
    write(path.with_suffix('.json'),dict(status='complete',fit=bind(fp),partition=fit['partition'],
        role=role,first=first,rows=count,method=method,coordinates=bind(path),parent_coordinates=parent['roles'][role],
        anchors=ar,containment=audit,independent_request_witnesses=witness.tolist(),bitwise_independent_requests=True,
        identity_fallback_rows=fallback,retained_source_anchor_fraction=coverage/count,
        teacher_support_dtype='float32',teacher_support_max_abs_export_error=export_error,teacher_support_containment=target_audit,
        training_only_support=True,query_interactions=False,first_canonical_batch_bitwise=method=='world_bce256_f32',
        insertion_seconds=insertion_seconds,elapsed_seconds=time.monotonic()-start,
        source=bind(Path(__file__)),registration=bind(regp),completed_utc=now()))
    print('PLACEMENT COMPLETE',name,method,role,first,count,insertion_seconds,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
