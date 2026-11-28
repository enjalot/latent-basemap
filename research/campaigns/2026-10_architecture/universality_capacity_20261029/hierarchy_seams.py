"""Prospective boundary diagnosis and fixed parent-view fallback for the atlas."""
from .common import *
from .jobs import spec, enqueue
from . import hierarchy_atlas as atlas, hierarchy_math as mathcore
from experiments.universality_capacity_20261028 import profiles
from experiments.benchmark_20261019 import metrics
import numpy as np
import sys
import time

REG=ROOT/'registrations/hierarchy-seam-policy-v1.json'
POPULATIONS=('65536','262144','262144-fixed65536')


def register():
    inputs=[__file__,atlas.__file__,mathcore.__file__,profiles.__file__,metrics.__file__]
    qualification=ROOT/'reports/seam-policy-qualification-v1.json'
    q=read(qualification);assert q['status']=='passed' and q['source']==bind(__file__)
    immutable(REG,dict(status='registered',experiment_id='UC-B2-H2-parent-fallback-v1',created_utc=now(),
        campaign=bind(ROOT/'operational-contract-v2.json'),parent=bind(atlas.REG),
        qualification=bind(qualification),
        sources=[bind(p) for p in inputs],datasets=['openalex','monet'],populations=list(POPULATIONS),
        question='Do frozen source-window boundaries exclude useful relationships or require discontinuous view changes, and what quality/payload tradeoff does an explicit fixed-parent fallback produce?',
        hypothesis='Routing source-boundary queries to the unchanged root overview restores excluded source-neighbor coverage but can sacrifice local tight detail and increase loaded candidates. This is a view-selection intervention, not improved chart geometry.',
        policy='Use the original H1 source boundary rule: minimum absolute ancestor split margin / training projection standard deviation <0.1. For those queries select the existing root_all view; otherwise select local_window. Threshold fixed before any H1 atlas quality outcome; no search or tuning. Root and chart coordinates remain unchanged.',
        controls='Compare the fixed policy with both always-local and always-root, paired on identical full-source truth, query families and reference IDs. Reuse exact existing per-query scores; recompute inverse budgets from switched exact rank arrays and check equality. Excluded mass remains in the denominator.',
        seams='Training-support similarity alignment only. Report root-to-child and sibling-view displacement / root RMS for all, original any-ancestor boundary, interior, and last-split boundary/interior cohorts. Last-split margin uses the frozen parent split of each sibling pair. Same-point disagreement is a diagnostic, not a measured continuous pan trajectory. Fallback avoiding a child transition is not proof of coordinate agreement.',
        profiles='All six budgets, family intervals, tails, zero recovery, full coverage, source excess, inverse unreachable fractions, per-owner summaries and loaded-candidate distributions. Existing per-frame density profiles remain bound; mixed views do not define one global geometry.',
        gates=dict(useful_B15_lower=.005,B2000_lower_guard=-.005,zero_B15_upper_guard=.01,
                   interpretation='Same exploratory useful-frontier margins as H1, not promotion or a family rejection. Movement is a descriptive mechanism measure with no retrofitted pass threshold.'),
        roles='Same65536training support,4096exposed dev queries and frozen clean prefixes. No new fitting, truth, evaluation roles, seed/draw replication or confirmation.',
        forecast=dict(gpu_stage_hours=0,cpu_core_hours_bound=(6*300*2+2*120*2)/3600,
                      summed_stage_disk_gib=.028,memory_gib_per_stage=2),
        stopping='Each policy cell300wall seconds and each movement cell120seconds. Dependency failures affect only their own cells; incomplete comparisons remain unresolved. No expensive chart-agreement fit is admitted by this diagnostic.'))
    for ds in ['openalex','monet']:
        folder=atlas.directory(ds)
        j=spec('18-seam-movement-'+ds,MODULE+'.hierarchy_seams',['movement',ds],threads=2,memory=2,
               seconds=120,disk=.002,outputs=[folder/'seam-movement-v1.json'],card='U7',
               experiment='UC-B2-H2-parent-fallback-v1',registration=REG,sources=inputs)
        enqueue(j,[dict(path=str(folder/'projection.json'),status='complete')])
        for pop in POPULATIONS:
            j=spec('19-seam-policy-'+ds+'-'+pop,MODULE+'.hierarchy_seams',['policy',ds,pop],threads=2,
                   memory=2,seconds=300,disk=.004,outputs=[folder/(pop+'-parent-fallback-v1.json')],
                   card='U7',experiment='UC-B2-H2-parent-fallback-v1',registration=REG,sources=inputs)
            enqueue(j,[dict(path=str(folder/(pop+'-'+m+'.json')),status='complete') for m in ['root_all','local_window']])


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    checked(r['parent']);return r


def mix_views(root,local,use_root):
    n=len(use_root)
    for key in ['query_ids','query_families','truth_offsets','truth_ids','truth_weights','budget_labels','requested_budget']:
        assert np.array_equal(root[key],local[key]),key
    flat=np.repeat(use_root,np.diff(local['truth_offsets']))
    result={}
    for k,v in local.items():
        if k in profiles.FLAT:
            result[k]=np.where(flat,root[k],v)
        elif isinstance(v,np.ndarray) and v.ndim>0 and len(v)==n:
            shape=(n,)+(1,)*(v.ndim-1)
            result[k]=np.where(use_root.reshape(shape),root[k],v)
        else:result[k]=v.copy() if isinstance(v,np.ndarray) else v
    result['uses_parent']=use_root
    inverse=profiles.inverse_budgets(result)
    assert np.array_equal(inverse,result['inverse_budget'])
    assert np.allclose(result['excluded_mass'][:,None]+result['eligible_but_missed']+result['recall'],1,atol=1e-12,rtol=0)
    return result


def features(v):
    return np.c_[v['recall'],(v['recall']==0).astype(float),v['coverage'],
                 v['top15_source_distance_excess'].mean(1),(v['inverse_budget']<0).astype(float),
                 v['eligible_reference_count']]


def summary(v):
    value=metrics._summary(v);families=v['query_families'];iv=v['inverse_budget']
    value['recall_uncertainty']=profiles.mean_intervals(v['recall'],families)
    value['coverage_uncertainty']=profiles.mean_intervals(v['coverage'][:,None],families)
    value['zero_recovery_fraction']=(v['recall']==0).mean(0).tolist()
    value['inverse_budget']=dict(targets=profiles.TARGETS.tolist(),unreachable_fraction=(iv<0).mean(0).tolist(),
        reached_only_quantiles=[np.quantile(iv[iv[:,j]>=0,j],[.1,.5,.9,.95,.99]).tolist() if (iv[:,j]>=0).any() else None for j in range(iv.shape[1])])
    value['source_window_cohorts']=metrics.score_cohorts(v,v['query_owner'],min_queries=30)
    value['loaded_candidates']=dict(mean=float(v['eligible_reference_count'].mean()),
        quantiles=np.quantile(v['eligible_reference_count'],[.1,.5,.9,.95,.99]).tolist(),
        scope='Eligible view payload per query; not actual source-index I/O, placement latency or total independent-query union.')
    return value


def policy(ds,population):
    start=time.monotonic();r=registry();assert population in POPULATIONS
    folder=atlas.directory(ds);paths=[folder/(population+'-'+m+'.json') for m in ['root_all','local_window']]
    manifests=[read(p) for p in paths]
    assert all(v['status']=='complete' for v in manifests)
    assert manifests[0]['truth_manifest']==manifests[1]['truth_manifest']
    root,local=[dict(np.load(checked(v['per_query']))) for v in manifests]
    assert len(root['query_ids'])==4096 and np.array_equal(root['boundary'],local['boundary'])
    mask=local['boundary'].astype(bool);value=mix_views(root,local,mask)
    cohorts=dict(all=np.arange(4096),boundary=np.flatnonzero(mask),interior=np.flatnonzero(~mask))
    groups={name:summary(profiles.subset(value,ix)) for name,ix in cohorts.items() if len(ix)>=30}
    comparisons=[]
    for base,binding in [(local,bind(paths[1])),(root,bind(paths[0]))]:
        paired=profiles.mean_intervals(features(value)-features(base),value['query_families'])
        ci=np.asarray(paired['ci95_percentile'])
        comparisons.append(dict(baseline=binding,paired=paired,
            useful_frontier=dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))))
    assert np.all(value['coverage']>=local['coverage']-1e-12)
    target=folder/(population+'-parent-fallback-v1.npz')
    np.savez_compressed(target,**{k:v for k,v in value.items() if isinstance(v,np.ndarray)})
    immutable(folder/(population+'-parent-fallback-v1.json'),dict(status='complete',registration=bind(REG),
        dataset=ds,population=population,inputs=[bind(p) for p in paths],per_query=bind(target),
        queries=4096,references=manifests[0]['references'],fallback_fraction=float(mask.mean()),
        groups=groups,comparisons=comparisons,
        feature_order=['recall:'+str(v) for v in value['budget_labels']]+['zero:'+str(v) for v in value['budget_labels']]+['coverage','mean_source_excess']+['unreachable:'+str(v) for v in profiles.TARGETS]+['loaded_candidates'],
        per_frame_density={m:v['density'] for m,v in zip(['root','local'],manifests)},
        validity='Exact per-query view selection; shared truth/role identities, recomputed inverse budgets, full-mass decomposition and nondecreasing coverage verified.',
        mechanism='Fixed parent fallback changes view/candidate membership. It does not train, move, blend, or repair local coordinates.',
        utility='Whole-population quality and loaded-candidate tradeoff. Interactive transition experience and complete serving latency remain separate.',
        promotion='Not assessed',uncertainty='Conditional paired family bootstrap; one fixed atlas per space and exposed dev roles.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def movement(ds):
    start=time.monotonic();registry();folder=atlas.directory(ds);p=read(folder/'projection.json')
    a=np.load(checked(p['arrays']));pre=read(folder/'prepare.json');router=dict(np.load(checked(pre['router'])))
    rootfit=read(folder/'global-fit.json');z=np.load(checked(rootfit['coordinates'])).astype(np.float64)
    radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean()));assert radius>0
    q,pos,ev=atlas.query_pack(ds,atlas.registry());x=q['vectors'][pos[:4096]].astype(np.float64)
    owner=a['query_owner'][:4096];node=(owner+16)//2
    last_margin=np.abs(np.einsum('ij,ij->i',x,router['vectors'][node],optimize=False)-router['thresholds'][node])/np.maximum(router['deviation'][node],1e-30)
    boundary=a['query_boundary_margin'][:4096]<.1;last_boundary=last_margin<.1
    assert np.all(~last_boundary|boundary)
    columns=np.c_[np.linalg.norm(a['queries_local_aligned'][:4096].astype(np.float64)-a['queries_global'][:4096],axis=1)/radius,
                  np.linalg.norm(a['queries_local_aligned'][:4096].astype(np.float64)-a['queries_sibling_aligned'][:4096],axis=1)/radius]
    assert np.isfinite(columns).all()
    cohorts=dict(all=np.arange(4096),boundary=np.flatnonzero(boundary),interior=np.flatnonzero(~boundary),
                 last_split_boundary=np.flatnonzero(last_boundary),last_split_interior=np.flatnonzero(~last_boundary))
    groups={}
    for name,ix in cohorts.items():
        if len(ix)<30:continue
        groups[name]=dict(queries=len(ix),displacement_quantiles=np.quantile(columns[ix],[.1,.5,.9,.95,.99],axis=0).T.tolist(),
                         mean_intervals=profiles.mean_intervals(columns[ix],a['query_families'][:4096][ix]))
    target=folder/'seam-movement-v1.npz'
    np.savez_compressed(target,query_ids=a['query_ids'][:4096],query_families=a['query_families'][:4096],
                        boundary=boundary,last_split_boundary=last_boundary,last_split_margin=last_margin,displacement=columns)
    immutable(folder/'seam-movement-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,
        projection=bind(folder/'projection.json'),per_query=bind(target),groups=groups,root_rms_radius=radius,
        metric_order=['root_to_child_over_root_rms','sibling_disagreement_over_root_rms'],quantiles=[.1,.5,.9,.95,.99],
        validity='Same frozen query IDs, frozen router and train-only frame alignment; no fitting to seam queries.',
        mechanism='Sibling views differ in support, target geometry and interpolation. Boundary cohorts diagnose association, not a unique cause or continuous crossing limit.',
        utility='Transition displacement evidence for named fixed charts; no universal perceptual tolerance is asserted.',
        promotion='Not assessed',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
