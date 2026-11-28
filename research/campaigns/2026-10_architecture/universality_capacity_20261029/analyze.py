"""Paired map utility, multi-scale geometry, and fixed-frame movement."""
from .common import *
from experiments.universality_capacity_20261028 import profiles,contrasts,multiscale_panel,measurement
import numpy as np
import sys,time
REG=ROOT/'registrations/analysis-v1.json'

def compare(name,u):
    t=time.monotonic();u=int(u);r=read(REG)
    for b in r['sources']:checked(b)
    fp=SECONDARY/'fits'/name/'fit.json';fit=read(fp);c=fit['cell'];ds=c['dataset'];n=c['n']
    before=PREV/'scores'/f'{ds}-n{n}-w1024-u{u}-clean-r1000000.json';after=ROOT/'scores'/f'{name}-u{u}.json'
    records,arrays=contrasts.loaded([before,after]);delta=contrasts.features(arrays[1])-contrasts.features(arrays[0]);a=arrays[0]
    baseline_fit=read(checked(c['baseline_fit']))
    if c['dimension']==2:assert fit['init_state_sha256']==baseline_fit['init_state_sha256'],'Changed initialization invalidates the declared2D contrast'
    er=read(PREV/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']));pos=a['query_pack_positions'];groups={}
    names=['recall:'+str(v) for v in a['budget_labels']]+['zero:'+str(v) for v in a['budget_labels']]+['inverse:'+str(v) for v in profiles.TARGETS]+['mean_top15_source_excess']
    for role,(lo,hi) in er['query_ranges'].items():
        ix=np.flatnonzero((pos>=lo)&(pos<hi))
        if not len(ix):continue
        ci=profiles.mean_intervals(delta[ix],q['families'][pos[ix]])
        groups[role]=dict(feature_names=names,**ci)
    cr=read(PREV/'data'/ds/'source-regions-v1/complete.json');labels=np.load(checked(cr['artifacts']))['query_labels'][pos]
    lo,hi=er['query_ranges']['dev'];dev=np.flatnonzero((pos>=lo)&(pos<hi));cohorts={}
    for k in np.unique(labels[dev]):
        ix=dev[labels[dev]==k]
        if len(ix)>=30:cohorts[str(int(k))]=dict(queries=len(ix),**profiles.mean_intervals(delta[ix],q['families'][pos[ix]]))
    equal=np.mean([v['mean'] for v in cohorts.values()],axis=0).tolist() if cohorts else None
    out=ROOT/'contrasts';out.mkdir(exist_ok=True)
    immutable(out/f'{name}-u{u}.json',dict(status='complete',registration=bind(REG),cell_id=name,dataset=ds,dimension=c['dimension'],update=u,fit=bind(fp),before=bind(before),after=bind(after),groups=groups,source_regions=cohorts,equal_eligible_region_mean_change=equal,region_scope='Frozen calibration-defined geometric regions, at least30 development queries. Equal-region point estimate over eligible regions only; not semantic categories or independent fit uncertainty.',unchanged_useful_B15_margin=.005,validity='Exact paired IDs, truth and budget identities.2D interventions additionally require the retained baseline initialization hash.',mechanism='Only the registered intervention; work/initialization/support controls are explicit.',utility='All paired recovery, zeros, inverse budgets, source-distance severity, endpoint tails and coverage retained.',promotion='Not assessed.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))

def geometry(name):
    t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    fit=read(SECONDARY/'fits'/name/'fit.json');c=fit['cell'];ds=c['dataset'];n=c['n'];u=fit['successful_updates']
    prp=SECONDARY/'projections'/name/'complete.json';pr=read(prp);cand=pr['models'][str(u)]
    bp=PREV/'data'/ds/f'projections-n{n}-v1/complete.json';baseline=read(bp)['models'][f'w1024-u{u}']
    er=read(PREV/'data'/ds/'evaluation-v1/complete.json');pack=np.load(checked(er['alignment']['alignment_check']));x=pack['vectors'].astype(np.float64);x/=np.linalg.norm(x,axis=1,keepdims=True)
    roles=read(PREV/'data'/ds/'roles.json');rows=np.load(checked(roles['records']['alignment_check']['selector']));components=np.load(PREV/'data'/ds/'components.u32.npy',mmap_mode='r');families=np.asarray(components[rows])
    z0=np.load(checked(baseline['coordinates']['alignment_check'])).astype(np.float64);z1=np.load(checked(cand['coordinates']['alignment_check'])).astype(np.float64)
    assert len(x)==len(z0)==len(z1)==16384
    values=[];correlations=[];boundaries=[]
    for z in [z0,z1]:
        v,rho,tie,count=multiscale_panel.measure(x,z,1024);values.append(v);correlations.append(rho);boundaries.append(tie)
    delta=values[1]-values[0];ci=profiles.mean_intervals(delta.reshape(1024,-1),families[:1024])
    movement=None
    if c['dimension']==2:
        zfit0=np.load(checked(baseline['coordinates']['alignment_fit']));zfit1=np.load(checked(cand['coordinates']['alignment_fit']))
        alignment=measurement.similarity_fit(zfit0,zfit1);check=measurement.alignment_check(z0,z1,alignment)
        movement=dict(normalized_rms=check['normalized_rms'],reflection=check['reflection'],quantile_levels=[0,.1,.5,.9,.95,.99,1],normalized_drift_quantiles=np.quantile(check['normalized_drift'],[0,.1,.5,.9,.95,.99,1]).tolist(),native_normalized_drift_quantiles=np.quantile(check['native_normalized_drift'],[0,.1,.5,.9,.95,.99,1]).tolist(),fit_role='alignment_fit only',check_role='alignment_check only')
    path=ROOT/'reports'/f'geometry-{name}.npz';np.savez_compressed(path,baseline=values[0],candidate=values[1],delta=delta,rank_spearman=np.asarray(correlations),boundary_tied=np.asarray(boundaries),query_ids=pack['ids'][:1024],query_families=families[:1024],ks=multiscale_panel.KS)
    immutable(ROOT/'reports'/f'geometry-{name}.json',dict(status='complete',registration=bind(REG),cell_id=name,dataset=ds,dimension=c['dimension'],update=u,baseline_projection=bind(bp),projection=bind(prp),per_query=bind(path),ks=multiscale_panel.KS.tolist(),metric_order=['QNX','RNX','trustworthiness','continuity'],paired_change=ci,baseline_mean=values[0].mean(0).tolist(),candidate_mean=values[1].mean(0).tolist(),movement=movement,movement_scope='Similarity-aligned heldout movement for same-dimensional2D maps; a cross-dimensional displacement is not reported as if2D and3D frames were interchangeable.',scope='1024 fixed queries within16384 alignment-check panel; broad geometry diagnostic, not full-corpus local recall.',promotion='Not assessed.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))

def density_compare(name,policy,refs):
    refs=int(refs);r=read(REG);fit=read(SECONDARY/'fits'/name/'fit.json');ds=fit['cell']['dataset']
    bp=PREV/'density-scores'/f'{ds}-n4000000-w1024-{policy}-r{refs}.json';ap=ROOT/'density-scores'/f'{name}-{policy}-r{refs}.json';before=read(bp);after=read(ap)
    er=read(PREV/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']));out={}
    for readout in ['current','fixed_1m_targets']:
        a,b=[dict(np.load(checked(v['per_query'][readout]))) for v in [before,after]]
        for key in ['query_ids','query_pack_positions','truth_offsets','truth_ids','truth_weights','budget_labels']:assert np.array_equal(a[key],b[key]),key
        delta=contrasts.features(b)-contrasts.features(a);out[readout]=dict(feature_names=['recall:'+str(v) for v in a['budget_labels']]+['zero:'+str(v) for v in a['budget_labels']]+['inverse:'+str(v) for v in profiles.TARGETS]+['mean_top15_source_excess'],**profiles.mean_intervals(delta,q['families'][a['query_pack_positions']]))
    immutable(ROOT/'reports'/f'density-contrast-{name}-{policy}-r{refs}.json',dict(status='complete',registration=bind(REG),cell_id=name,dataset=ds,reference_policy=policy,reference_rows=refs,baseline=bind(bp),candidate=bind(ap),readouts=out,scope='Conditional paired families on fixed1024 density-dev queries, CPU-coordinate path. Clean unseen and serving populations remain separate.',completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
