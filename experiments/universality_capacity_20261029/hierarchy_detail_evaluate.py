"""Exact paired dimension profiles and train-aligned 3D seam diagnostics."""
from .common import *
from . import hierarchy_detail as study, hierarchy_atlas as atlas, hierarchy_math as geometry
from .hierarchy_evaluate import measured_score, eligible
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import summary, features
from experiments.universality_capacity_20261028 import observed_training, profiles, sources
from experiments.benchmark_20261019 import truth, metrics
import numpy as np
import time


def qualify_ranks():
    rng=np.random.default_rng(301042)
    x=rng.normal(size=(512,19)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
    x[2]=x[1];ids=(np.arange(512)*7+1).astype(np.uint32);qi=ids[:16]
    tr=truth.build_truth(x[:16],x,qi.astype(np.int64),ids.astype(np.int64),'cosine')
    rm=rng.normal(size=(512,3));rm[:4]=0;qm=rm[:16].copy();owner=np.arange(512)%16
    for restricted in (False,True):
        kw=eligible(owner[:16],owner,ids) if restricted else {}
        a=measured_score(qm,rm,qi,ids,tr,owner[:16],owner,restricted)
        b=metrics.score_exact(qm,rm,qi,ids,tr,scaled_fractions=(.0001,.001,.01),**kw)
        for key in ('recall','coverage','rank_strictly_closer','rank_tie_count'):
            assert np.array_equal(a[key],b[key]),key
        # Independent top15 oracle also covers queries with zero truth coverage.
        for i in range(len(qi)):
            ix=np.flatnonzero((ids!=qi[i]) & ((owner==owner[i]) if restricted else np.ones(len(ids),bool)))
            delta=np.square(rm[ix]-qm[i]).sum(1)
            expect=ix[np.lexsort((ids[ix],delta))[:15]]
            assert np.array_equal(a['map_top15_reference_positions'][i],expect)
        assert np.allclose(a['excluded_mass'][:,None]+a['eligible_but_missed']+a['recall'],1,atol=1e-12,rtol=0)
        pos=np.array([7,2,0]);sub=canonical_subtruth(tr,pos,qi[pos])
        check=measured_score(qm[pos],rm,qi[pos],ids,sub,owner[pos],owner,restricted)
        assert np.array_equal(check['recall'],a['recall'][pos])
    return dict(dimension=3,source_ties_and_map_ties=True,self_exclusion=True,
                restricted_and_unrestricted_dense_ranks_exact=True,independent_top15_exact=True,
                canonical_uint32_storage_ids=True,subset_reorder_exact=True,full_mass_decomposition=True)


def score(ds,population,model):
    start=time.monotonic();reg=study.registry();out=study.directory(ds);parent=atlas.directory(ds)
    assert model in study.MODELS and population in study.POPULATIONS
    pr=read(out/'projection.json');a=np.load(checked(pr['arrays']))
    prepared=read(checked(reg['datasets'][ds]['prepare']));router=np.load(checked(prepared['router']))
    fitted=population=='fitted';fixed=population=='262144-fixed65536';restricted=model=='local_window'
    mode='local' if restricted else 'global'
    if fitted:
        tier=atlas.N;fit=read(out/(mode+'-fit.json'));rm=np.load(checked(fit['coordinates']));qm=rm[:512]
        ri=np.asarray(router['training_ids'],np.int64);qi=ri[:512]
        ro=router['training_owner'];qo=ro[:512];families=router['training_families'][:512]
        trpath=parent/'truth-fitted';positions=np.arange(512);pilot_pos=np.arange(64);boundary=None
    else:
        tier=262144 if fixed else int(population)
        qm=a['queries_'+mode];rm=a['reference_'+mode][:tier]
        qi=np.asarray(a['query_ids'],np.int64);ri=np.asarray(a['reference_ids'][:tier],np.int64)
        qo=a['query_owner'];ro=a['reference_owner'][:tier];families=a['query_families'][:4096]
        trpath=checked(pr['fixed_truth']).parent if fixed else parent/f'truth-clean-{tier}'
        positions=np.arange(4096);pilot_pos=np.arange(4096,4352)
        boundary=a['query_boundary_margin'][:4096]<.1
    tr=observed_training.load_truth(trpath)
    pilot=canonical_subtruth(tr,pilot_pos,qi[pilot_pos]);tick=time.monotonic()
    measured_score(qm[pilot_pos],rm,qi[pilot_pos],ri,pilot,qo[pilot_pos],ro,restricted)
    pilot_seconds=time.monotonic()-tick;forecast=4*pilot_seconds*len(positions)/len(pilot_pos)+60
    tag=population+'-'+model
    immutable(out/(tag+'-score-admission.json'),dict(status='admitted' if forecast<1200-(time.monotonic()-start) else 'resource_limited',
        registration=bind(study.REG),timing_role='fitted64' if fitted else 'calibration256',
        pilot_seconds=pilot_seconds,forecast_remaining_seconds=forecast,created_utc=now()))
    assert forecast<1200-(time.monotonic()-start),'Full profile forecast exceeds registered1200second stage'
    use=canonical_subtruth(tr,positions,qi[positions]);tick=time.monotonic()
    result=measured_score(qm[positions],rm,qi[positions],ri,use,qo[positions],ro,restricted)
    rank_seconds=time.monotonic()-tick
    source=sources.Source(ds);role=source.role('train_A_1000000',tier) if fitted else source.role('reference_clean',tier)
    assert np.array_equal(role.ids,ri)
    top=result['map_top15_reference_positions'];assert (top>=0).all()
    unique,inv=np.unique(top,return_inverse=True);x=role[unique];lookup=inv.reshape(top.shape)
    if fitted: qx=role[positions]
    else:
        q,pp,ev=atlas.query_pack(ds,atlas.registry());qx=q['vectors'][pp[:4096]]
    excess=np.empty(top.shape,np.float64)
    for i in range(len(positions)):
        d=truth.source_distances(qx[i],x[lookup[i]],'cosine')
        excess[i]=np.maximum(np.asarray(d,np.float64)-float(use['cutoff'][i]),0)
    result.update(top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(result),
                  query_ids=qi[positions],query_families=families,query_owner=qo[positions])
    if boundary is not None: result['boundary']=boundary
    p=out/(tag+'.npz');np.savez_compressed(p,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
    cohorts=dict(all=np.arange(len(positions)))
    if boundary is not None: cohorts.update(boundary=np.flatnonzero(boundary),interior=np.flatnonzero(~boundary))
    groups={label:summary(profiles.subset(result,ix)) for label,ix in cohorts.items() if len(ix)>=30}
    density=[]
    for label in (range(16) if restricted else [-1]):
        ix=np.flatnonzero(ro==label) if label>=0 else np.arange(len(rm))
        z=np.asarray(rm[ix],np.float64);_,counts=np.unique(z,axis=0,return_counts=True)
        density.append(dict(chart=int(label),rows=len(ix),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),
                            unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    immutable(out/(tag+'.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,
        population=population,model=model,dimensions=3,queries=len(positions),references=tier,
        projection=bind(out/'projection.json'),per_query=bind(p),groups=groups,density=density,
        truth_manifest=bind(trpath/'truth.json'),target_policy='Fixed65536source targets with262144candidate competition' if fixed else 'Current source15 at named population',
        validity='Exact supplied graphs, unchanged roles and anchors, complete source ties, canonical IDs, self exclusion and3D ranking qualified.',
        mechanism='Dimension-only native chart recipe within each matched graph/window/insertion pair; initialization shape and floating-point optimization stream necessarily differ.',
        utility='Whole-source quality/tail/coverage/density profile in named3D view; no concatenated-global-map claim.',promotion='Not assessed',
        rank_seconds=rank_seconds,elapsed_seconds=time.monotonic()-start,source_pca_verified_rows=source.verified_rows,completed_utc=now()))
    source.close()


def compare(ds,population):
    start=time.monotonic();study.registry();out=study.directory(ds);pairs=[];changes=[]
    for model in study.MODELS:
        paths=[atlas.directory(ds)/(population+'-'+model+'.json'),out/(population+'-'+model+'.json')]
        records=[read(p) for p in paths];before,after=[dict(np.load(checked(v['per_query']))) for v in records]
        assert records[0]['truth_manifest']==records[1]['truth_manifest']
        for key in ('query_ids','query_families','truth_offsets','truth_ids','truth_weights','budget_labels','coverage','eligible_reference_count'):
            assert np.array_equal(before[key],after[key]),key
        delta=features(after)-features(before);ci=profiles.mean_intervals(delta,after['query_families']);bounds=np.asarray(ci['ci95_percentile'])
        changes.append(delta)
        pairs.append(dict(model=model,before=bind(paths[0]),after=bind(paths[1]),paired=ci,
            useful_frontier=dict(useful_B15=bool(bounds[0,0]>.005),B2000_guard=bool(bounds[2,0]>=-.005),zero_B15_guard=bool(bounds[6,1]<=.01))))
    interaction=profiles.mean_intervals(changes[1]-changes[0],after['query_families'])
    immutable(out/(population+'-contrasts.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,
        population=population,comparisons=pairs,local_minus_global_dimension_effect=interaction,
        feature_order=['recall:'+str(v) for v in after['budget_labels']]+['zero:'+str(v) for v in after['budget_labels']]+['coverage','mean_source_excess']+['unreachable:'+str(v) for v in profiles.TARGETS]+['loaded_candidates'],
        interaction_scope='Paired descriptive difference of2D→3D effects under existing global versus local systems; graph target and negative populations differ between those systems.',
        uncertainty='2000paired family bootstrap, conditional on fixed fits, exposed dev roles and these two spaces; not simultaneous, fit-seed or draw uncertainty.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def movement(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease();start=time.monotonic();r=study.registry();out=study.directory(ds)
    pr=read(out/'projection.json');a=np.load(checked(pr['arrays']))
    prior=read(checked(r['datasets'][ds]['projection']));old=np.load(checked(prior['arrays']))
    prepared=read(checked(r['datasets'][ds]['prepare']));router=dict(np.load(checked(prepared['router'])))
    source,role,x=atlas.support(ds);assert atlas.sha_bytes(x)==prepared['support_sha256']
    fits={m:read(out/(m+'-fit.json')) for m in ('global','local')}
    z={m:np.load(checked(v['coordinates'])) for m,v in fits.items()}
    before_hash={m:atlas.sha_bytes(v) for m,v in z.items()}
    root2=np.load(checked(read(checked(r['datasets'][ds]['global-fit']))['coordinates']))
    plane=np.c_[root2,np.zeros(len(root2),np.float32)]
    q,pos,ev=atlas.query_pack(ds,atlas.registry());qx=q['vectors'][pos];qi=q['ids'][pos];owner=a['query_owner']
    tick=time.monotonic();nn,dd=atlas.local_search(x,qx,role.ids,qi,router['training_owner'],owner^1)
    sibling_seconds=time.monotonic()-tick
    node=(owner[:4096]+16)//2
    last_margin=np.abs(np.einsum('ij,ij->i',qx[:4096].astype(np.float64),router['vectors'][node],optimize=False)-router['thresholds'][node])/np.maximum(router['deviation'][node],1e-30)
    boundary=a['query_boundary_margin'][:4096]<.1;last=last_margin<.1
    cohorts=dict(all=np.arange(4096),boundary=np.flatnonzero(boundary),interior=np.flatnonzero(~boundary),
                 last_split_boundary=np.flatnonzero(last),last_split_interior=np.flatnonzero(~last))
    arrays=dict(query_ids=qi[:4096],query_families=a['query_families'][:4096],boundary=boundary,last_split_boundary=last)
    reports={};transforms={}
    for target,parent,root_queries in [('native3d',z['global'],a['queries_global']),('overview2d_plane',plane,np.c_[old['queries_global'],np.zeros(len(qi),np.float32)])]:
        aligned,transform=geometry.align_charts(z['local'],parent,router['training_owner'])
        local=geometry.interpolation(aligned,old['queries_local_neighbors'],old['queries_local_distances'])
        sibling=geometry.interpolation(aligned,nn,dd)
        radius=float(np.sqrt(np.square(parent.astype(np.float64)-parent.astype(np.float64).mean(0)).sum(1).mean()))
        delta=local[:4096].astype(np.float64)-root_queries[:4096];seam=local[:4096].astype(np.float64)-sibling[:4096]
        columns=np.c_[np.linalg.norm(delta,axis=1),np.linalg.norm(seam,axis=1),np.linalg.norm(delta[:,:2],axis=1),np.abs(delta[:,2]),np.linalg.norm(seam[:,:2],axis=1),np.abs(seam[:,2])]/radius
        assert np.isfinite(columns).all()
        groups={name:dict(queries=len(ix),displacement_quantiles=np.quantile(columns[ix],[.1,.5,.9,.95,.99],axis=0).T.tolist(),
                         mean_intervals=profiles.mean_intervals(columns[ix],a['query_families'][:4096][ix])) for name,ix in cohorts.items() if len(ix)>=30}
        reports[target]=dict(root_rms_radius=radius,groups=groups)
        arrays[target+'_displacement']=columns
        transforms.update({target+'_'+k:v for k,v in transform.items()})
    assert all(before_hash[m]==atlas.sha_bytes(v) for m,v in z.items())
    np.savez_compressed(out/'movement.npz',**arrays);np.savez_compressed(out/'frame-transforms.npz',**transforms)
    immutable(out/'movement.json',dict(status='complete',registration=bind(study.REG),dataset=ds,
        projection=bind(out/'projection.json'),per_query=bind(out/'movement.npz'),transforms=bind(out/'frame-transforms.npz'),
        frames=reports,metric_order=['root_child_norm','sibling_norm','root_child_xy','root_child_abs_z','sibling_xy','sibling_abs_z'],
        quantiles=[.1,.5,.9,.95,.99],sibling_anchor_seconds=sibling_seconds,
        validity='Alignment uses training support only; every old chart remains unchanged. Samequery/sibling views use identical frozen source/PCA router and source15anchor recipe.',
        mechanism='Same-point frame disagreement under named alignment gauges. The2Dplane leaves out-of-plane reflection unidentified; this is not a learned shared3Daxis or continuous-crossing trajectory.',
        utility='Root/child and sibling movement by boundary cohort; no perceptual pass threshold or universal seam claim.',promotion='Not assessed',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()
