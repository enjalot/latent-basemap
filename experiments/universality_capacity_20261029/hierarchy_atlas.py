"""Training-only fixed atlas: role checks, exact graphs and unseen placement."""
from .common import *
from . import hierarchy_math as mathcore
from experiments.universality_capacity_20261028 import sources
import numpy as np
import sys
import time

REG = ROOT/'registrations/hierarchy-atlas-v1.json'
N = 65536
TIERS = (65536, 262144)


def directory(ds):
    return ROOT/'hierarchy'/ds/'atlas-v1'


def registry():
    r = read(REG)
    for b in r['sources']:
        checked(b)
    return r


def support(ds):
    s = sources.Source(ds)
    r = registry(); assert bind(s.role_path) == r['datasets'][ds]['roles']
    role = s.role('train_A_1000000', N)
    x = role.materialize()
    assert x.shape == (N,768) and np.isfinite(x).all()
    return s, role, x


def prepare(ds):
    from threadpoolctl import threadpool_limits
    start = time.monotonic(); r = registry(); s, role, x = support(ds)
    ev = read(checked(r['datasets'][ds]['evaluation']))
    q = np.load(checked(ev['queries']))
    components = np.load(PREV/'data'/ds/'components.u32.npy',mmap_mode='r')
    train_f = components[role.rows]
    ref = s.role('reference_clean',max(TIERS)); ref_f=components[ref.rows]
    qa,qb=ev['query_ranges']['dev'];ca,cb=ev['query_ranges']['calibration']
    qpos=np.r_[np.arange(qa,qb),np.arange(ca,cb)]
    assert not np.intersect1d(train_f,ref_f).size
    assert not np.intersect1d(train_f,q['families'][qpos]).size
    assert not np.intersect1d(ref_f,q['families'][qpos]).size
    t=time.monotonic()
    with threadpool_limits(limits=4):
        router=mathcore.build_router(x)
    owner=mathcore.route(x,router)
    assert np.array_equal(mathcore.route(x[:128][::-1],router)[::-1],owner[:128])
    assert np.array_equal(np.concatenate([mathcore.route(a[None],router) for a in x[:64]]),owner[:64])
    out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'router.npz',**router,training_owner=owner,training_ids=role.ids,
                        training_rows=role.rows,training_families=train_f)
    immutable(out/'prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,
        router=bind(out/'router.npz'),training_role=s.roles['records']['train_A_1000000'],prefix_rows=N,
        role_policy='First65536 reserved A1M training rows; full-family disjointness from dev/calibration and clean references verified.',
        support_sha256=sha_bytes(x),source_pca_verified_rows=s.verified_rows,source_bindings=s.source_bindings,
        leaf_counts=np.bincount(owner,minlength=16).tolist(),router_seconds=time.monotonic()-t,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    s.close()


def sha_bytes(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def qualify_gpu():
    registry();rng=np.random.default_rng(291030)
    x=rng.normal(size=(513,23)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
    x[2]=x[1];ids=np.arange(len(x),dtype=np.int64)*7+3
    q=x[:33].copy();qi=ids[:33]
    a,d=mathcore.nearest(q,x,qi,ids)
    b,e=mathcore.nearest(q[::-1],x,qi[::-1],ids)
    assert np.array_equal(a,b[::-1]) and np.array_equal(d,e[::-1])
    for i in [0,1,2,32]:
        b,e=mathcore.nearest(q[i:i+1],x,qi[i:i+1],ids)
        assert np.array_equal(a[i:i+1],b) and np.array_equal(d[i:i+1],e)
    witness=mathcore.check_search(q,x,qi,ids,a,d)
    layout=rng.normal(size=(len(x),2)).astype(np.float32)
    z=mathcore.interpolation(layout,a,d)
    assert np.array_equal(z,mathcore.interpolation(layout,a[::-1],d[::-1])[::-1])
    immutable(ROOT/'reports/hierarchy-atlas-gpu-qualification-v1.json',dict(status='complete',
        registration=bind(REG),completed_utc=now(),witness=witness,
        exact_reverse_singleton_distance_and_id_parity=True,duplicate_self_exclusion=True,
        rowwise_interpolation_exact=True))


def graphs(ds):
    start=time.monotonic();r=registry();s,role,x=support(ds);out=directory(ds)
    prepared=read(out/'prepare.json');assert sha_bytes(x)==prepared['support_sha256']
    router=dict(np.load(checked(prepared['router'])));owner=router['training_owner']
    ids=np.asarray(role.ids);t=time.monotonic()
    pilot_i,pilot_d=mathcore.nearest(x[:256],x,ids[:256],ids)
    pilot=time.monotonic()-t
    forecast=4*pilot*N/256*1.5+120
    immutable(out/'graph-cost-admission.json',dict(status='admitted' if forecast<1200-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),pilot_seconds=pilot,forecast_remaining_seconds=forecast,created_utc=now()))
    assert forecast<1200-(time.monotonic()-start),'Exact graph forecast exceeds bounded stage'
    gi=np.empty((N,15),np.int32);gd=np.empty((N,15),np.float32)
    gi[:256],gd[:256]=pilot_i,pilot_d
    gi[256:],gd[256:]=mathcore.nearest(x[256:],x,ids[256:],ids)
    global_witness=mathcore.check_search(x,x,ids,ids,gi,gd)
    li=np.empty_like(gi);ld=np.empty_like(gd);local_witness=[]
    for label in range(16):
        rows=np.flatnonzero(owner==label)
        a,b=mathcore.nearest(x[rows],x[rows],ids[rows],ids[rows])
        local_witness.append(mathcore.check_search(x[rows],x[rows],ids[rows],ids[rows],a,b,witnesses=2))
        li[rows],ld[rows]=rows[a],b
    np.savez_compressed(out/'graphs.npz',global_indices=gi,global_distances=gd,
                        local_indices=li,local_distances=ld)
    cross=(owner[gi]!=owner[:,None]).mean(1)
    immutable(out/'graphs.json',dict(status='complete',registration=bind(REG),dataset=ds,
        preparation=bind(out/'prepare.json'),graphs=bind(out/'graphs.npz'),global_witness=global_witness,
        local_witness=local_witness,global_graph_cross_leaf_fraction=float(cross.mean()),
        cross_leaf_quantiles=np.quantile(cross,[0,.1,.5,.9,.99,1]).tolist(),
        target_scope='Global graph uses all65536 support rows; local graphs use each frozen leaf. Target/radius and negative-population changes are part of this decomposition, not isolated model capacity.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    s.close()


def query_pack(ds,r):
    ev=read(checked(r['datasets'][ds]['evaluation']));q=np.load(checked(ev['queries']))
    a,b=ev['query_ranges']['dev'];c,d=ev['query_ranges']['calibration']
    assert b-a==4096 and d-c==1024
    pos=np.r_[np.arange(a,b),np.arange(c,d)]
    return q,pos,ev


def local_search(x,q,ids,qi,owner,qowner):
    nn=np.empty((len(q),15),np.int32);dist=np.empty((len(q),15),np.float32)
    for label in range(16):
        rows=np.flatnonzero(owner==label);queries=np.flatnonzero(qowner==label)
        if len(queries):
            a,b=mathcore.nearest(q[queries],x[rows],qi[queries],ids[rows])
            nn[queries],dist[queries]=rows[a],b
    return nn,dist


def project(ds):
    from experiments.benchmark_20261019.truth_gpu import build_truth_gpu
    from experiments.benchmark_20261019.truth import save_truth
    start=time.monotonic();r=registry();s,role,x=support(ds);out=directory(ds)
    prepared=read(out/'prepare.json');assert sha_bytes(x)==prepared['support_sha256']
    router=dict(np.load(checked(prepared['router'])));owner=router['training_owner']
    fit_records={mode:read(out/(mode+'-fit.json')) for mode in ['global','local']}
    layouts={mode:np.load(checked(f['coordinates'])) for mode,f in fit_records.items()}
    before_hash={mode:sha_bytes(v) for mode,v in layouts.items()}
    aligned,transforms=mathcore.align_charts(layouts['local'],layouts['global'],owner)
    q,pos,ev=query_pack(ds,r);qx=q['vectors'][pos];qi=q['ids'][pos]
    qowner=mathcore.route(qx,router)
    cal=qx[4096:];cal_ids=qi[4096:];co=qowner[4096:]
    t=time.monotonic();cn,cd=mathcore.nearest(cal,x,cal_ids,role.ids);cold_search=time.monotonic()-t
    t=time.monotonic();cl,ce=local_search(x,cal,role.ids,cal_ids,owner,co);local_seconds=time.monotonic()-t
    t=time.monotonic();wn,wd=mathcore.nearest(cal,x,cal_ids,role.ids);warm_global=time.monotonic()-t
    t=time.monotonic();wl,we=local_search(x,cal,role.ids,cal_ids,owner,co);warm_local=time.monotonic()-t
    assert np.array_equal(wn,cn) and np.array_equal(wd,cd) and np.array_equal(wl,cl) and np.array_equal(we,ce)
    revn,revd=mathcore.nearest(cal[:16][::-1],x,cal_ids[:16][::-1],role.ids)
    assert np.array_equal(cn[:16],revn[::-1]) and np.array_equal(cd[:16],revd[::-1])
    sn,sd=mathcore.nearest(cal[:1],x,cal_ids[:1],role.ids)
    assert np.array_equal(cn[:1],sn) and np.array_equal(cd[:1],sd)
    for label in np.unique(co[:32]):
        z=np.flatnonzero(co[:32]==label);a,b=local_search(x,cal[z][::-1],role.ids,cal_ids[z][::-1],owner,co[z][::-1])
        assert np.array_equal(cl[z],a[::-1]) and np.array_equal(ce[z],b[::-1])
    forecast=2*(warm_global+warm_local)*(max(TIERS)+len(qx))/1024+180
    immutable(out/'projection-cost-admission.json',dict(status='admitted' if forecast<1200-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),calibration_rows=1024,global_search_seconds=cold_search,local_search_seconds=local_seconds,
        warm_global_search_seconds=warm_global,warm_local_search_seconds=warm_local,
        forecast_remaining_seconds=forecast,reverse_singleton_and_local_reorder_exact=True,created_utc=now()))
    assert forecast<1200-(time.monotonic()-start),'Projection forecast exceeds bounded stage'
    refrole=s.role('reference_clean',max(TIERS));load=time.monotonic();rx=refrole.materialize();read_seconds=time.monotonic()-load
    ri=np.asarray(refrole.ids);rt=time.monotonic();rowner=mathcore.route(rx,router);routing_seconds=time.monotonic()-rt
    arrays=dict(query_ids=qi,query_positions=pos,query_families=q['families'][pos],query_owner=qowner,
                query_boundary_margin=mathcore.boundary_margin(qx,router),
                reference_ids=ri,reference_owner=rowner,training_owner=owner)
    costs={}
    for name,a,ids,labels in [('queries',qx,qi,qowner),('reference',rx,ri,rowner)]:
        tick=time.monotonic();gn,gd=mathcore.nearest(a,x,ids,role.ids);global_seconds=time.monotonic()-tick
        tick=time.monotonic();ln,ld=local_search(x,a,role.ids,ids,owner,labels);ls=time.monotonic()-tick
        tick=time.monotonic()
        arrays[name+'_global']=mathcore.interpolation(layouts['global'],gn,gd)
        arrays[name+'_root_local_anchors']=mathcore.interpolation(layouts['global'],ln,ld)
        arrays[name+'_local']=mathcore.interpolation(layouts['local'],ln,ld)
        arrays[name+'_local_aligned']=mathcore.interpolation(aligned,ln,ld)
        arrays[name+'_global_neighbors'],arrays[name+'_global_distances']=gn,gd
        arrays[name+'_local_neighbors'],arrays[name+'_local_distances']=ln,ld
        costs[name]=dict(rows=len(a),global_search_seconds=global_seconds,local_search_seconds=ls,
                         coordinate_seconds=time.monotonic()-tick,
                         global_witness=mathcore.check_search(a,x,ids,role.ids,gn,gd,witnesses=2))
    # A sibling chart is a second frozen view of the same query, not an extra reference fit.
    an,ad=local_search(x,qx,role.ids,qi,owner,qowner^1)
    arrays['queries_sibling_aligned']=mathcore.interpolation(aligned,an,ad)
    np.savez_compressed(out/'projection.npz',**arrays)
    np.savez_compressed(out/'frame-transforms.npz',**transforms)
    truths={}
    for tier in TIERS:
        tick=time.monotonic()
        tr=build_truth_gpu(qx,rx[:tier],qi,ri[:tier],'cosine')
        save_truth(tr,out/f'truth-clean-{tier}')
        truths[str(tier)]=dict(manifest=bind(out/f'truth-clean-{tier}'/'truth.json'),seconds=time.monotonic()-tick)
    tr=build_truth_gpu(x[:512],x,np.asarray(role.ids[:512]),np.asarray(role.ids),'cosine')
    save_truth(tr,out/'truth-fitted')
    truths['fitted']=dict(manifest=bind(out/'truth-fitted/truth.json'))
    assert all(sha_bytes(v)==before_hash[mode] for mode,v in layouts.items())
    reloaded=dict(np.load(out/'router.npz'))
    assert np.array_equal(qowner,mathcore.route(qx,reloaded))
    for mode,v in layouts.items():
        assert np.array_equal(v,np.load(checked(fit_records[mode]['coordinates'])))
    root_radius=float(np.sqrt(np.square(layouts['global'].astype(np.float64)-layouts['global'].mean(0)).sum(1).mean()))
    movement=np.linalg.norm(arrays['queries_local_aligned'].astype(np.float64)-arrays['queries_global'],axis=1)/root_radius
    seam=np.linalg.norm(arrays['queries_local_aligned'].astype(np.float64)-arrays['queries_sibling_aligned'],axis=1)/root_radius
    immutable(out/'projection.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,
        preparation=bind(out/'prepare.json'),fits={mode:bind(out/(mode+'-fit.json')) for mode in layouts},
        arrays=bind(out/'projection.npz'),transforms=bind(out/'frame-transforms.npz'),truths=truths,
        evaluation=r['datasets'][ds]['evaluation'],reference_loading_seconds=read_seconds,routing_seconds=routing_seconds,
        search_and_projection=costs,calibration_global_search_seconds=cold_search,calibration_local_search_seconds=local_seconds,
        calibration_warm_global_search_seconds=warm_global,calibration_warm_local_search_seconds=warm_local,
        global_source_state_bytes=int(x.nbytes),router_bytes=(out/'router.npz').stat().st_size,
        source_state_policy='Support vectors reconstructed in RAM from inherited canonical roles; not copied to campaign disk. Count cold source loading/PCA and support resident bytes in addition to stored router/coordinates. No compressed-index claim.',
        persistent_coordinate_checks=dict(support_bytes_unchanged=True,router_reload_exact=True,layout_reload_exact=True,
            source_anchor_reverse_singleton_exact=True,local_query_membership_exact=True),
        movement=dict(scope='4096dev query changes after training-support similarity alignment; conditional chart-to-root comparison, not one global chart geometry.',quantiles=[.1,.5,.9,.95,.99],
            root_to_child_over_root_rms=np.quantile(movement[:4096],[.1,.5,.9,.95,.99]).tolist(),
            sibling_disagreement_over_root_rms=np.quantile(seam[:4096],[.1,.5,.9,.95,.99]).tolist()),
        timing_scope='Prototype exhaustive GPU search includes support transfer and query transfer inside each call. Coordinate interpolation and source loading separate. Complete new overview+child placement needs both searches and routing. Warm calibration process timings are not a cold-process interactive latency claim.',
        source_pca_verified_rows=s.verified_rows,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    s.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
