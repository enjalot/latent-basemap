"""H48: predeclared stream-batch cost diagnostic and unchanged H47 map."""
import time
ENTRY_TIME=time.monotonic()
from .common import *
from . import tapered_root_pipeline as old,tapered_root_performance as old_performance
from .reference_identity_cache import clone
import numpy as np
import hashlib
import sys

REG=ROOT/'registrations/hierarchy-tapered-root-bulk-v1.json'
QUAL=ROOT/'reports/hierarchy-tapered-root-bulk-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-tapered-root-bulk-enrollment-v1.json'
EXPERIMENT='UC-B2-H48-tapered-root-bulk-v1'
PARENT,WINDOWS,cutoff,native,truth=old.PARENT,old.WINDOWS,old.cutoff,old.native,old.truth
BULK_OFFSETS=(0,480000,980000)
make_request=old.make_request


def directory(ds):return ROOT/'hierarchy'/ds/'tapered-root-bulk-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    assert tuple(r['bulk_offsets'])==BULK_OFFSETS
    return r


def load(ds):return clone(old.load,registry=registry)(ds)


def forecast_value(compute,io,inherited):
    return 4*max(compute)/20000*(1000000+5120)+2*max(inherited/4,max(io)/20000*1000000)+120


def qualify():
    r=registry();assert read(checked(r['inherited_pipeline_qualification']))['status']=='passed'
    a=forecast_value([1,2,3],[.1,.2,.3],100)
    assert a==4*3/20000*1005120+2*25+120
    assert forecast_value([3,1,2],[.3,.1,.2],100)==a
    assert forecast_value([1,2,4],[.1,.2,.3],100)>a
    assert forecast_value([1,2,3],[1,2,3],100)>a
    immutable(QUAL,dict(status='passed',registration=bind(REG),pipeline_numerics_inherited=r['inherited_pipeline_qualification'],
        worst_observation_forecast_exact=True,order_invariance=True,slower_compute_or_io_increases_bound=True,
        scope='No numerical map recipe change or scientific replication; new cost hypothesis only.',completed_utc=now()))


def diagnostic(ds):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    r,inp,pre,states,role,source,support,x,layouts,retained,oldroot=load(ds);request=make_request(r,states,support,x,layouts)
    q,pos,_=PARENT.atlas.query_pack(ds,PARENT.atlas.registry());qi=role['query_ids'];qx=q['vectors'][pos]
    request(qx[4096:4128],qi[4096:4128]);tick=time.monotonic();small,_=request(qx[4096:5120],qi[4096:5120]);small_seconds=time.monotonic()-tick
    assert np.array_equal(small['old_root'],oldroot['queries_global'][4096:5120])
    reference=source.role('reference_clean',1000000);assert np.array_equal(reference.ids,role['reference_ids'][:1000000]);order=np.argsort(reference.rows,kind='stable');records=[]
    for offset in BULK_OFFSETS:
        ix=order[offset:offset+20000];tick=time.monotonic();v=reference[ix];read_seconds=time.monotonic()-tick
        tick=time.monotonic();result,_=request(v,reference.ids[ix]);compute_seconds=time.monotonic()-tick
        assert np.array_equal(result['old_root'],oldroot['reference_global'][ix])
        for n in WINDOWS:
            same=result[f'owner_{n}']==states[n]['reference_owner'][ix]
            assert np.array_equal(result[f'local_{n}'][same],retained[n]['reference_dense'][ix[same]])
        records.append(dict(offset=offset,rows=len(ix),positions_sha256=PARENT.atlas.sha_bytes(ix),source_vectors_sha256=PARENT.atlas.sha_bytes(v),
            source_ids_sha256=PARENT.atlas.sha_bytes(np.asarray(reference.ids[ix],np.int64)),source_read_seconds=read_seconds,compute_seconds=compute_seconds,
            candidate_coordinate_hashes={k:PARENT.atlas.sha_bytes(z) for k,z in result.items()},
            owner_counts={str(n):np.bincount(result[f'owner_{n}'],minlength=n).tolist() for n in WINDOWS},
            original_root_and_unchanged_owner_native_coordinates_exact=True))
    oldio=read(checked(inp['root_projection']))['source_read_seconds'];forecast=forecast_value([x['compute_seconds'] for x in records],[x['source_read_seconds'] for x in records],oldio)
    immutable(out/'bulk-timing.json',dict(status='complete',scientific_status='complete',registration=bind(REG),dataset=ds,
        small_request_rows=1024,small_request_compute_seconds=small_seconds,bulk_observations=records,inherited4M_source_read_seconds=oldio,
        forecast_remaining_seconds=forecast,formula='4*worst20k compute/20000*(1M+5120)+2*max(inherited4M source IO/4,worst20k source IO/20000*1M)+120',
        execution_bound_seconds=1800,source_pca_verified_rows=source.verified_rows,
        scope='One small request and three predeclared early/middle/late stream batches. No source-quality outcome or full reference coordinate cache. Maxima, not best timing or a tuned batch size, govern the new execution gate.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def score(ds,window):return clone(old.score,registry=registry,directory=directory,REG=REG)(ds,window)
def compare(ds):return clone(old.compare,registry=registry,directory=directory,REG=REG)(ds)
def movement(ds):return clone(old.movement,registry=registry,directory=directory,REG=REG)(ds)
def performance(ds):return clone(old_performance.run,study=sys.modules[__name__],ENTRY_TIME=ENTRY_TIME)(ds)


def project(ds):
    start=time.monotonic();assert read(QUAL)['status']=='passed';out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    r,inp,pre,states,role,source,support,x,layouts,old,oldroot=load(ds);request=make_request(r,states,support,x,layouts)
    q,pos,_=PARENT.atlas.query_pack(ds,PARENT.atlas.registry());qx=q['vectors'][pos];qi=np.asarray(role['query_ids'],np.int64)
    assert np.array_equal(q['ids'][pos],qi)
    diagnostic=read(out/'bulk-timing.json');assert diagnostic['scientific_status']=='complete'
    forecast=diagnostic['forecast_remaining_seconds'];remaining=1800-(time.monotonic()-start)
    immutable(out/'projection-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),diagnostic=bind(out/'bulk-timing.json'),
        forecast_remaining_seconds=forecast,remaining_bound_seconds=remaining,original_bound_seconds=1800,
        formula='4*worst registered20k compute per row*(1M+5120)+2*max(inherited4M source IO/4,worst20k source IO per row*1M)+120',created_utc=now()))
    if forecast>=remaining:
        immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='Registered end-to-end projection cost gate',completed_utc=now()));source.close();return
    query,_=request(qx,qi);assert np.array_equal(query['old_root'],oldroot['queries_global'])
    for ix in (np.arange(4127,4095,-1),np.array([4096]),np.r_[4096:4128,4096]):
        check,_=request(qx[ix],qi[ix])
        for k in query:assert np.array_equal(check[k],query[k][ix]),k
    control,_=request(qx[4096:5120],qi[4096:5120],False)
    for n in WINDOWS:
        assert np.array_equal(control['local_'+str(n)],old[n]['queries_dense'][4096:5120])
        same=query['owner_'+str(n)]==states[n]['query_owner'];assert np.array_equal(query['local_'+str(n)][same],old[n]['queries_dense'][same])
    arrays={'queries_'+k:v for k,v in query.items() if k!='old_root'}
    reference=source.role('reference_clean',1000000);assert np.array_equal(reference.ids,role['reference_ids'][:1000000])
    for k,v in query.items():
        if k!='old_root':arrays['reference_'+k]=np.empty((1000000,*v.shape[1:]),v.dtype)
    order=np.argsort(reference.rows,kind='stable');load_seconds=compute_seconds=0.;digest=hashlib.sha256();unchanged={n:0 for n in WINDOWS}
    for begin in range(0,1000000,20000):
        ix=order[begin:begin+20000];tick=time.monotonic();v=reference[ix];load_seconds+=time.monotonic()-tick
        digest.update(ix.tobytes());digest.update(v.tobytes());tick=time.monotonic();value,_=request(v,reference.ids[ix]);compute_seconds+=time.monotonic()-tick
        assert np.array_equal(value['old_root'],oldroot['reference_global'][ix])
        for n in WINDOWS:
            same=value['owner_'+str(n)]==states[n]['reference_owner'][ix]
            assert np.array_equal(value['local_'+str(n)][same],old[n]['reference_dense'][ix[same]])
            unchanged[n]+=int(same.sum())
        for k,z in value.items():
            if k!='old_root':arrays['reference_'+k][ix]=z
        if begin%200000==0:write(out/'projection-live.json',dict(status='running',completed_rows=begin+len(ix),source_read_seconds=load_seconds,compute_seconds=compute_seconds,updated_utc=now()))
    ix=np.array([0,999999,32,0]);value,_=request(reference[ix],reference.ids[ix])
    for k,z in value.items():
        if k!='old_root':assert np.array_equal(z,arrays['reference_'+k][ix])
    # Same frozen H44 brackets: this is a finite movement diagnostic, not a new path search.
    h=read(checked(inp['boundary_paths']));ha=np.load(checked(h['arrays']));vectors=ha['vectors'].reshape(-1,768)
    nn,dd=PARENT.fast.nearest(vectors,x[:65536],np.arange(len(vectors),dtype=np.int64)+2**62,support.ids[:65536])
    before=PARENT.geometry.interpolation(states[16]['root_training'][:65536],nn,dd)
    assert np.array_equal(before.reshape(-1,2,2),ha['root'])
    after,_,fallback=cutoff.interpolate(states[16]['root_training'][:65536],nn,dd,True)
    arrays.update(boundary_old_root=before.reshape(-1,2,2),boundary_new_root=after.reshape(-1,2,2),boundary_fallback=fallback.reshape(-1,2))
    for record in diagnostic['bulk_observations']:
        ix=order[record['offset']:record['offset']+20000]
        assert PARENT.atlas.sha_bytes(ix)==record['positions_sha256']
        for key,binding in record['candidate_coordinate_hashes'].items():
            if key!='old_root':assert PARENT.atlas.sha_bytes(arrays['reference_'+key][ix])==binding,key
    p=out/'projection.npz';np.savez_compressed(p,**arrays)
    with np.load(p) as check:
        for k,v in arrays.items():assert np.array_equal(check[k],v),k
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,arrays=bind(p),query_ids_sha256=truth.array_sha256(qi),reference_ids_sha256=truth.array_sha256(np.asarray(reference.ids,np.int64)),
        unchanged_owner_reference_rows=unchanged,unchanged_owner_local_coordinates_exact=True,all_old_root_coordinates_exact=True,
        original_calibration_native_coordinates_exact=True,singleton_reverse_duplicate_reference_reload_exact=True,
        root_fallback_queries=int(query['fallback'].sum()),root_fallback_references=int(arrays['reference_fallback'].sum()),
        source_stream_sha256=digest.hexdigest(),source_read_seconds=load_seconds,compute_seconds=compute_seconds,source_pca_verified_rows=source.verified_rows,
        scope='New frozen root insertion version, original root support/tree and native fits fixed. Root coordinates and routing can change relative to the old version. New arrivals do not mutate any existing coordinates within either version.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),projection=bind(out/'projection.json'),completed_utc=now()));source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
