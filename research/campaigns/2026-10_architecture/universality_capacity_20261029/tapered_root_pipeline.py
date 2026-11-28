"""H47: one fixed cutoff-tapered overview with existing native detail maps."""
from .common import *
from . import root_cutoff_diagnostic as cutoff
from . import finer_support as native
from . import finer_atlas_evaluate as exact
from .hierarchy_score_ids_v3 import canonical_subtruth
from .window_population_evaluate import groups,add_metadata,pair,feature_names
from .hierarchy_seams import features
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import truth
import numpy as np
import hashlib
import sys
import time

REG=ROOT/'registrations/hierarchy-tapered-root-pipeline-v1.json'
QUAL=ROOT/'reports/hierarchy-tapered-root-pipeline-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-tapered-root-pipeline-enrollment-v1.json'
EXPERIMENT='UC-B2-H47-tapered-root-pipeline-v1'
PARENT=cutoff.paths.parent
WINDOWS=(16,64)


def directory(ds):return ROOT/'hierarchy'/ds/'tapered-root-pipeline-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def qualify():
    r=registry();rng=np.random.default_rng(301047);records=[]
    assert read(checked(r['cutoff_qualification']))['status']=='passed'
    layout=rng.normal(size=(257,2)).astype(np.float32)
    for kind in ('random','cutoff_ties','all_tied','tiny_span'):
        nn=np.stack([rng.choice(257,15,replace=False) for _ in range(33)])
        dd=np.sort(rng.uniform(.01,1,(33,15)).astype(np.float32),axis=1)
        if kind=='cutoff_ties':dd[:,-4:]=dd[:,-1:]
        if kind=='all_tied':dd[:]=.125
        if kind=='tiny_span':dd=np.sort(rng.uniform(0,1e-8,(33,15)).astype(np.float32),axis=1)
        old,w,_=cutoff.interpolate(layout,nn,dd);z,weight,fallback=cutoff.interpolate(layout,nn,dd,True)
        assert np.array_equal(old,PARENT.geometry.interpolation(layout,nn,dd))
        assert np.isfinite(z).all() and np.all(weight>=0) and np.allclose(weight.sum(1),1,rtol=0,atol=2e-15)
        if kind=='all_tied':assert fallback.all()
        else:assert not fallback.any() and (weight[:,-1]==0).all()
        for ix in (np.arange(32,-1,-1),np.array([0]),np.r_[0:8,0]):
            zz,ww,ff=cutoff.interpolate(layout,nn[ix],dd[ix],True)
            assert np.array_equal(zz,z[ix]) and np.array_equal(ww,weight[ix]) and np.array_equal(ff,fallback[ix])
        records.append(dict(kind=kind,original_exact=True,new_singleton_reverse_duplicate_exact=True,cutoff_zero_or_explicit_fallback=True))
    immutable(QUAL,dict(status='passed',registration=bind(REG),float32_distance_fixtures=records,
        inherited_source_neighbor_and_native_kernel_qualifications=r['inherited_qualifications'],completed_utc=now()))


def load(ds):
    r=registry();inp=r['inputs'][ds];pre=read(checked(inp['prepare_16']));states={16:dict(np.load(checked(pre['state']))),64:dict(np.load(checked(inp['state_64'])))}
    roles=np.load(checked(pre['roles']));source=sources.Source(ds)
    assert source.source_bindings==pre['source_bindings'] and bind(source.role_path)==inp['source_roles']
    support=source.role('train_A_1000000',262144);x=support.materialize();assert PARENT.atlas.sha_bytes(x)==pre['support_sha256']
    assert np.array_equal(support.ids,states[16]['training_ids']) and np.array_equal(support.ids,states[64]['training_ids'])
    layout={n:np.load(checked(read(checked(inp['fits'][str(n)]))['coordinates'])) for n in WINDOWS}
    retained={n:dict(np.load(checked(inp['retained'][str(n)]))) for n in WINDOWS}
    rootfile=np.load(checked(read(checked(inp['root_projection']))['arrays']))
    oldroot={k:rootfile[k] for k in ('queries_global','reference_global','query_owner','reference_owner')}
    states[16].update(query_owner=oldroot['query_owner'],reference_owner=oldroot['reference_owner'])
    return r,inp,pre,states,roles,source,support,x,layout,retained,oldroot


def make_request(r,states,support,x,layouts,windows=WINDOWS):
    root=states[16]['root_training'][:65536]
    def request(v,ids,taper=True):
        tick=time.monotonic();nn,dd=PARENT.fast.nearest(v,x[:65536],ids,support.ids[:65536])
        original=PARENT.geometry.interpolation(root,nn,dd);z,w,fallback=cutoff.interpolate(root,nn,dd,taper)
        if not taper:assert np.array_equal(z,original)
        rootdone=time.monotonic();owners={n:(PARENT.spatial.route(z,states[n],4 if n==16 else 6)-n).astype(np.uint8) for n in windows}
        if len(windows)==2:assert np.array_equal(owners[64]//4,owners[16])
        routed=time.monotonic()
        result=dict(root=z,old_root=original,fallback=fallback)
        for n in windows:
            result['owner_'+str(n)]=owners[n]
            nn,dd=native.fine.local_search(x,v,support.ids,ids,states[n]['training_owner'],owners[n])
            result['local_'+str(n)],_=PARENT.kernel.place(layouts[n],nn,dd,owners[n],states[n]['negative_candidates'],r['kernel']['a'],r['kernel']['b'],0.)
        end=time.monotonic()
        return result,dict(root_lookup_and_interpolation_seconds=rootdone-tick,routing_seconds=routed-rootdone,local_insertions_seconds=end-routed,request_compute_seconds=end-tick)
    return request


def project(ds):
    start=time.monotonic();assert read(QUAL)['status']=='passed';out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    r,inp,pre,states,role,source,support,x,layouts,old,oldroot=load(ds);request=make_request(r,states,support,x,layouts)
    q,pos,_=PARENT.atlas.query_pack(ds,PARENT.atlas.registry());qx=q['vectors'][pos];qi=np.asarray(role['query_ids'],np.int64)
    assert np.array_equal(q['ids'][pos],qi)
    warm,_=request(qx[4096:4128],qi[4096:4128]);tick=time.monotonic();pilot,_=request(qx[4096:5120],qi[4096:5120]);elapsed=time.monotonic()-tick
    oldio=read(checked(inp['root_projection']))['source_read_seconds'];forecast=4*elapsed*(1000000+5120)/1024+2*oldio/4+120
    remaining=1800-(time.monotonic()-start)
    immutable(out/'projection-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),pilot_rows=1024,pilot_seconds=elapsed,
        forecast_remaining_seconds=forecast,remaining_bound_seconds=remaining,original_bound_seconds=1800,
        formula='4*warm calibration1024 compute*(1M+5120)/1024 +2*inherited4M source IO/4 +120',created_utc=now()))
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


def score(ds,window):
    n=int(window);assert n in WINDOWS;start=time.monotonic();r=registry();out=directory(ds);inp=r['inputs'][ds]
    if not (out/'projection.json').exists():
        immutable(out/f'score-{n}-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No valid bounded projection',completed_utc=now()));return
    a=np.load(checked(read(out/'projection.json')['arrays']));pre=read(checked(inp['prepare_16']));role=np.load(checked(pre['roles']));selected=role['selected_positions']
    qm,rm=a[f'queries_local_{n}'],a[f'reference_local_{n}'];qo,ro=a[f'queries_owner_{n}'],a[f'reference_owner_{n}']
    qi=np.asarray(role['query_ids'],np.int64);ri=np.asarray(role['reference_ids'][:1000000],np.int64)
    tr=observed_training.load_truth(checked(inp['truth']).parent);assert tr['query_ids_sha256']==truth.array_sha256(qi) and tr['reference_ids_sha256']==truth.array_sha256(ri)
    cal=np.arange(4096,5120);witness=[];fallback=[]
    for owner in np.unique(qo):
        choices=cal[qo[cal]==owner]
        if not len(choices):choices=np.flatnonzero(qo==owner);fallback.append(int(owner))
        witness.append(int(choices[0]))
    witness=np.asarray(witness,np.int64);pilot=np.unique(np.r_[np.arange(4096,4352),witness]);tick=time.monotonic()
    vc=exact.partitioned_score(qm[pilot],rm,qi[pilot],ri,canonical_subtruth(tr,pilot,qi[pilot]),qo[pilot],ro);elapsed=time.monotonic()-tick
    oracle=exact.independent_oracle(qm[witness],rm,qi[witness],ri,canonical_subtruth(tr,witness,qi[witness]),qo[witness],ro,profiles.subset(vc,np.searchsorted(pilot,witness)))
    forecast=4*elapsed*len(selected)/len(pilot)+60
    immutable(out/f'score-{n}-cost.json',dict(status='admitted' if forecast<600-(time.monotonic()-start) else 'resource_limited',registration=bind(REG),pilot_seconds=elapsed,pilot_rows=len(pilot),forecast_remaining_seconds=forecast,bound_seconds=600,oracle=oracle,noncalibration_witness_owners=fallback,created_utc=now()))
    assert forecast<600-(time.monotonic()-start),'Registered score cost gate'
    sub=canonical_subtruth(tr,selected,qi[selected]);tick=time.monotonic();v=exact.partitioned_score(qm[selected],rm,qi[selected],ri,sub,qo[selected],ro);rank_seconds=time.monotonic()-tick
    source=sources.Source(ds);reference=source.role('reference_clean',1000000);assert np.array_equal(reference.ids,ri)
    q,pos,_=PARENT.atlas.query_pack(ds,PARENT.atlas.registry());top=v['map_top15_reference_positions'];assert (top>=0).all();unique,inv=np.unique(top,return_inverse=True);x=reference[unique];lookup=inv.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(len(selected)):
        d=truth.source_distances(q['vectors'][pos[selected[i]]],x[lookup[i]],'cosine');excess[i]=np.maximum(np.asarray(d,np.float64)-float(sub['cutoff'][i]),0)
    v.update(top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(v));cohort=np.load(checked(read(checked(inp['cohort_projection']))['arrays']));add_metadata(v,role,selected,cohort);v['routing_owner']=qo[selected]
    old=dict(np.load(checked(read(checked(inp['baseline_profiles'][str(n)]))['per_query'])));pair(old,v,same_coverage=False)
    density=[]
    for owner in np.unique(ro):
        z=np.asarray(rm[ro==owner],np.float64);_,counts=np.unique(z,axis=0,return_counts=True)
        density.append(dict(window=int(owner),rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    p=out/f'profile-{n}.npz';np.savez_compressed(p,**{k:a for k,a in v.items() if isinstance(a,np.ndarray)})
    immutable(out/f'profile-{n}.json',dict(status='complete',registration=bind(REG),dataset=ds,windows=n,queries=len(selected),references=1000000,per_query=bind(p),truth_manifest=inp['truth'],groups=groups(v),density=density,calibration_oracle=oracle,noncalibration_witness_owners=fallback,rank_seconds=rank_seconds,source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/f'score-{n}-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),profile=bind(out/f'profile-{n}.json'),completed_utc=now()));source.close()


def compare(ds):
    r=registry();out=directory(ds);comparisons=[];missing=[]
    for n in WINDOWS:
        p=out/f'profile-{n}.json'
        if not p.exists():missing.append(n);continue
        baseline=r['inputs'][ds]['baseline_profiles'][str(n)];a=dict(np.load(checked(read(checked(baseline))['per_query'])));b=dict(np.load(checked(read(p)['per_query'])));pair(a,b,same_coverage=False)
        delta=features(b)-features(a);families=b['query_families'];cohorts=dict(all=np.arange(len(families)),source_boundary=np.flatnonzero(b['boundary']),source_interior=np.flatnonzero(~b['boundary']),overview_boundary=np.flatnonzero(b['overview_boundary']),overview_interior=np.flatnonzero(~b['overview_boundary']))
        cohorts.update({f'original_overview_window_{i}':np.flatnonzero(b['query_owner']==i) for i in range(16)})
        g={k:profiles.mean_intervals(delta[ix],families[ix]) for k,ix in cohorts.items() if len(ix)>=30};ci=np.asarray(g['all']['ci95_percentile'])
        comparisons.append(dict(windows=n,baseline=baseline,candidate=bind(p),groups=g,
            registered_quality_preservation=dict(B15=bool(ci[0,0]>=-.005),B250=bool(ci[1,0]>=-.005),B2000=bool(ci[2,0]>=-.005),zero_B15=bool(ci[6,1]<=.01))))
    immutable(out/'contrasts.json',dict(status='complete',scientific_status='partial' if missing else 'complete',registration=bind(REG),dataset=ds,comparisons=comparisons,unavailable_windows=missing,
        scope='Root cutoff taper changes root coordinates, routing, reference visibility and routed native placement. Original teacher fits and tree stay fixed. Quality preservation is separate from finite-root smoothness; not an isolated learned-capacity effect.',uncertainty='Conditional exposed-family intervals on frozen fits. No seed/draw, confirmation, transfer or full-population inference.',promotion='Not assessed',completed_utc=now()))


def movement(ds):
    r=registry();out=directory(ds);inp=r['inputs'][ds]
    if not (out/'projection.json').exists():
        immutable(out/'movement.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No valid bounded projection',completed_utc=now()));return
    a=np.load(checked(read(out/'projection.json')['arrays']));pre=read(checked(inp['prepare_16']));role=np.load(checked(pre['roles']));state=np.load(checked(pre['state']));selected=role['selected_positions'];families=role['query_families'][selected]
    oldroot=np.load(checked(read(checked(inp['root_projection']))['arrays']));root=state['root_training'][:65536].astype(np.float64);rms=float(np.sqrt(np.square(root-root.mean(0)).sum(1).mean()));records=[]
    for n in WINDOWS:
        old=np.load(checked(inp['retained'][str(n)]));states=oldroot if n==16 else np.load(checked(inp['state_64']));owner=a[f'queries_owner_{n}'];original=states['query_owner'];trans={k:old['alignment_'+k] for k in ('rotation','scale','translation')}
        baseline=native.fine.apply_transform(old['queries_dense'],original,trans);assert np.array_equal(baseline,old['queries_dense_aligned'])
        current=native.fine.apply_transform(a[f'queries_local_{n}'],owner,trans);same=owner==original;assert np.array_equal(current[same],baseline[same])
        old_dis=np.linalg.norm(baseline.astype(np.float64)-np.c_[oldroot['queries_global'],np.zeros(len(owner))],axis=1)/rms
        new_dis=np.linalg.norm(current.astype(np.float64)-np.c_[a['queries_root'],np.zeros(len(owner))],axis=1)/rms
        values=np.c_[owner!=original,np.linalg.norm(a['queries_root'].astype(np.float64)-oldroot['queries_global'],axis=1)/rms,np.linalg.norm(current.astype(np.float64)-baseline,axis=1)/rms,old_dis,new_dis,new_dis-old_dis]
        p=out/f'movement-{n}.npz';np.savez_compressed(p,query_ids=role['query_ids'][selected],families=families,values=values[selected],old_aligned=baseline[selected],new_aligned=current[selected])
        records.append(dict(windows=n,per_query=bind(p),mean_intervals=profiles.mean_intervals(values[selected],families),unchanged_owner_coordinates_exact=True,
            reference_owner_change_fraction=float(np.mean(a[f'reference_owner_{n}']!=states['reference_owner'][:1000000])),new_reference_owner_counts=np.bincount(a[f'reference_owner_{n}'],minlength=n).tolist()))
    h=read(checked(inp['boundary_paths']));boundary=[]
    for i,snap in enumerate(h['snapshots']):
        before=a['boundary_old_root'][i];after=a['boundary_new_root'][i]
        boundary.append(dict(**snap,old_root_gap=float(np.linalg.norm(before[1].astype(np.float64)-before[0])),new_root_gap=float(np.linalg.norm(after[1].astype(np.float64)-after[0])),taper_fallback=a['boundary_fallback'][i].tolist()))
    immutable(out/'movement.json',dict(status='complete',scientific_status='complete',registration=bind(REG),dataset=ds,records=records,boundary_traces=boundary,
        features=['owner_changed','root_shift_over_root_RMS','aligned_detail_shift_over_root_RMS','old_detail_overview_disagreement','new_detail_overview_disagreement','disagreement_change'],
        frame='Original training-only chart alignment to the shared root-z0 gauge is frozen. Native coordinates across unrelated charts are never directly subtracted. These display-frame shifts are not a global continuity guarantee.',
        boundary_scope='Same original H44 finite brackets, all steps; no re-bisection of the new router and no assertion that local head seams disappear.',completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
