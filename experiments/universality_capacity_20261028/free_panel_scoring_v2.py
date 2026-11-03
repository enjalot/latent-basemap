"""Canonical signed-ID repair for the registered fitted-panel scorer."""
from .common import *
from .jobs import spec,enqueue
from . import free_panel as parent
from .free_panel import panel,Q,N,ms,profiles
import numpy as np
import sys,time
REG=ROOT/'registrations/U4-free-panel-scoring-v2.json'


def qualify():
    from experiments.benchmark_20261019 import metrics,truth
    controls=parent.qualify()
    unsigned=np.arange(31,dtype=np.uint32)+100000
    ids=unsigned.astype(np.int64)
    tr=dict(offsets=np.array([0,15]),ids=unsigned[1:16],weights=np.ones(15),query_ids_sha256=truth.array_sha256(ids[:1]),reference_ids_set_sha256=truth.array_sha256(ids),metric='fixture',backend='fixture')
    v=metrics.score_exact(np.zeros((1,2)),np.zeros((31,2)),unsigned[:1],unsigned,tr,scaled_fractions=metrics.SCALED_FRACTIONS)
    assert np.array_equal(v['recall'][0,:3],[.5,1.,1.])
    controls['unsigned_real_format_signed_hash_identity']=True
    return controls


def qualify_real():
    from experiments.benchmark_20261019 import metrics,truth
    from threadpoolctl import threadpool_limits
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    controls=qualify();witnesses=[]
    with threadpool_limits(limits=2):
        for ds in ['monet','openalex']:
            x,raw,families,bindings=panel(ds);ids=raw.astype(np.int64)
            p=ROOT/'data'/ds/'projections-n1000000-v1/complete.json';pr=read(p);z=np.load(checked(pr['models']['w1024-u650874']['coordinates']['alignment_fit'])).astype(np.float64)
            h=np.clip(1-x@x[0],0,2);h[0]=np.inf;cut=np.partition(h,14)[14];take=np.flatnonzero(h<=cut);w=np.ones(len(take));border=h[take]==cut;w[border]=(15-np.count_nonzero(h<cut))/np.count_nonzero(border)
            tr=dict(offsets=np.array([0,len(take)]),ids=ids[take],weights=w,query_ids_sha256=truth.array_sha256(ids[:1]),reference_ids_set_sha256=truth.array_sha256(np.sort(ids)),metric='cosine',backend='fixture-real-identity')
            result=metrics.score_exact(z[:1],z,ids[:1],ids,tr,scaled_fractions=metrics.SCALED_FRACTIONS)
            expected=ms.compare_distances(h[1:],metrics._map_distance(z[0],z)[1:],ms.KS)[0][0,0]
            assert np.allclose(result['coverage'],1,atol=1e-12,rtol=0) and np.isclose(result['recall'][0,0],expected,atol=1e-12,rtol=0)
            witnesses.append(dict(dataset=ds,source_dtype=str(raw.dtype),canonical_dtype=str(ids.dtype),identities_preserved=bool(np.array_equal(raw,ids)),coverage_one=True,B15_QNX15_agreement=True,inputs=bindings,projection=bind(p)))
    immutable(ROOT/'reports/free-panel-scoring-qualification-v2.json',dict(status='qualified',registration=bind(REG),controls=controls,real_panel_witnesses=witnesses,elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def score(identity):
    from experiments.benchmark_20261019 import metrics,truth
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    controls=qualify();c=next(c for c in reg['cells'] if c['id']==identity);ds=c['dataset'];x,ids,families,bindings=panel(ds);ids=ids.astype(np.int64)
    if c['kind']=='free':
        fp=ROOT/'data'/ds/f"free-panel-d{c['dimension']}-v1/fit.json";f=read(fp);assert f['status']=='complete' and f['inputs']==bindings;z=np.load(checked(f['coordinates'])).astype(np.float64);projection=dict(fit=bind(fp),coordinates=f['coordinates'])
    else:
        p=ROOT/'data'/ds/(f"projections-n{c['training_n']}-v1" if c['dimension']==2 else 'dimension-projections-v1')/'complete.json';r=read(p);assert r['status']=='complete';model=r['models'][f"w{c['width']}-u650874"];z=np.load(checked(model['coordinates']['alignment_fit'])).astype(np.float64);projection=dict(projection=bind(p),coordinates=model['coordinates']['alignment_fit'],fit=model['fit'],model=model['model'])
    assert z.shape==(N,c['dimension']) and np.isfinite(z).all();offsets=[0];tids=[];weights=[];cutoffs=[];high=[];scale=[];rho=[];ties=[];map_radii=[]
    with threadpool_limits(limits=2):
        for i in range(Q):
            h=np.clip(1-x@x[i],0,2);h[i]=np.inf;cut=np.partition(h,14)[14];take=np.flatnonzero(h<=cut);w=np.ones(len(take));border=h[take]==cut;w[border]=(15-np.count_nonzero(h<cut))/np.count_nonzero(border)
            assert np.isclose(w.sum(),15,rtol=0,atol=1e-12);offsets.append(offsets[-1]+len(take));tids.append(ids[take]);weights.append(w);cutoffs.append(cut);high.append(h)
            keep=np.arange(N)!=i;low=metrics._map_distance(z[i],z)[keep];v,r,t,_=ms.compare_distances(h[keep],low,ms.KS);scale.append(v);rho.append(r);ties.append(t);map_radii.append(np.partition(low,14)[14])
        high=np.asarray(high);tr=dict(offsets=np.asarray(offsets,np.int64),ids=np.concatenate(tids),weights=np.concatenate(weights),cutoff=np.asarray(cutoffs),query_ids_sha256=truth.array_sha256(ids[:Q]),reference_ids_set_sha256=truth.array_sha256(np.sort(ids)),metric='cosine',backend='numpy-cpu-fp64-rowwise-dot',distance_arithmetic='Canonical panel vectors renormalized inFP64; clipped1-minus-dot',tie_policy='Complete exactFP64source cutoff ties retained fractionally')
        a=metrics.score_exact(z[:Q],z,ids[:Q],ids,tr,scaled_fractions=metrics.SCALED_FRACTIONS)
        a['top15_source_distance_excess']=np.maximum(high[np.arange(Q)[:,None],a['map_top15_reference_positions']]-np.asarray(cutoffs)[:,None],0)
        a['inverse_budget']=profiles.inverse_budgets(a);a['query_ids']=ids[:Q];a['query_families']=families[:Q];scale=np.asarray(scale);rho=np.asarray(rho)
        assert np.allclose(a['recall'][:,0],scale[:,0,0],rtol=0,atol=1e-12) and np.allclose(a['coverage'],1,rtol=0,atol=1e-12)
        summary=metrics._summary(a);summary['zero_recovery_fraction']=(a['recall']==0).mean(0).tolist();summary['recall_uncertainty']=profiles.mean_intervals(a['recall'],families[:Q])
        summary['inverse_budget']=dict(targets=profiles.TARGETS.tolist(),quantile_levels=[.1,.5,.9,.95,.99],matrix_orientation='quantile_by_target',quantiles=np.quantile(a['inverse_budget'],[.1,.5,.9,.95,.99],axis=0).tolist())
        sz=z.astype(np.float32);sz[sz==0]=0;unique=len(np.unique(sz,axis=0));density_rho=float(spearmanr(cutoffs,map_radii).statistic) if np.ptp(map_radii)>0 and np.ptp(cutoffs)>0 else None
        scale_ci=profiles.mean_intervals(scale.reshape(Q,-1),families[:Q]);valid=np.isfinite(rho);rho_ci=profiles.mean_intervals(rho[valid,None],families[:Q][valid]) if valid.any() else None
    ap=ROOT/'reports'/f'free-panel-score-{identity}-v2.npz';payload={k:v for k,v in a.items() if isinstance(v,np.ndarray)};payload.update(scale_metrics=scale,rank_spearman=rho,boundary_tied=np.asarray(ties),source15_radius=np.asarray(cutoffs),map15_radius_squared=np.asarray(map_radii));np.savez_compressed(ap,**payload)
    immutable(ROOT/'reports'/f'free-panel-score-{identity}-v2.json',dict(status='complete',experiment_id=reg['experiment_id'],registration=bind(REG),cell=c,inputs=bindings,projection=projection,queries=Q,references=N,eligible_per_query=N-1,query_role='alignment_fit panel; transductively fitted for free layouts, absent from original neural training',
        per_query=bind(ap),profile=summary,ks=ms.KS.tolist(),scale_metric_order=['QNX','RNX','trustworthiness','continuity'],scale_estimates=scale_ci,rank_spearman=dict(defined_queries=int(valid.sum()),total_queries=Q,uncertainty=rho_ci),
        boundary_tied_query_fraction=np.asarray(ties).mean(0).tolist(),density=dict(unique_coordinate_rows=unique,coordinate_collision_fraction=1-unique/N,source_map15_radius_spearman=density_rho,scope='Exact coordinate equality and descriptive rank association on this small fixed panel'),controls=controls,
        validity='Exact source/query identities, complete boundary ties, self exclusion and B15/QNX15 agreement passed.',mechanism='Fitted panel attainability versus neural projection; information, objective and optimization budgets differ.',utility='Only the fixed16384panel. No unseen-query/free-layout service or catalog-density claim.',promotion='Not assessed.',uncertainty='Conditional2000query-family intervals for fixed fits/panel; no fitting, reference-draw or simultaneous coverage.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def contrast(identity):
    from threadpoolctl import threadpool_limits
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    c=next(v for v in reg['comparisons'] if v['id']==identity);pp=[ROOT/'reports'/f"free-panel-score-{c[k]}-v2.json" for k in ['before','after']];rr=[read(p) for p in pp];a,b=[dict(np.load(checked(r['per_query']))) for r in rr]
    assert rr[0]['inputs']==rr[1]['inputs']
    for key in ['query_ids','query_families','truth_offsets','truth_ids','truth_weights','budget_labels']:assert np.array_equal(a[key],b[key])
    def values(v):return np.c_[v['recall'],(v['recall']==0).astype(float),v['inverse_budget'],v['top15_source_distance_excess'].mean(1)]
    names=['recall:'+str(v) for v in a['budget_labels']]+['zero:'+str(v) for v in a['budget_labels']]+['inverse:'+str(v) for v in profiles.TARGETS]+['mean_top15_source_excess']
    with threadpool_limits(limits=2):
        quality=profiles.mean_intervals(values(b)-values(a),a['query_families']);scale=profiles.mean_intervals((b['scale_metrics']-a['scale_metrics']).reshape(Q,-1),a['query_families'])
    immutable(ROOT/'reports'/f'free-panel-contrast-{identity}-v2.json',dict(status='complete',registration=bind(REG),**c,endpoints=[bind(p) for p in pp],direction='after minus before',feature_order=names,quality_effects=quality,scale_effects=scale,ks=ms.KS.tolist(),scale_metric_order=rr[0]['scale_metric_order'],scope='Conditional paired family intervals on identical panel queries; transductive fitted geometry versus neural projection has different training information and objective, not a clean generalization/architecture effect.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))



if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
