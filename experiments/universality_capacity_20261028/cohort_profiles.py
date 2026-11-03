"""Matched observational source-cohort profiles and fixed failure examples."""
from .common import *
from .jobs import spec,enqueue
from . import profiles,contrasts,source_cohorts,sources
import numpy as np
import sys,time,csv

REG=ROOT/'registrations/U5-observational-cohort-profiles-v1.json'
CELLS=contrasts.CELLS
BUDGETS=['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct']
FEATURES=['recall:'+x for x in BUDGETS]+['zero:'+x for x in BUDGETS]+['mean_top15_source_excess']


def register():
    files=[__file__,profiles.__file__,contrasts.__file__,source_cohorts.__file__,sources.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U5-observational-cohort-profiles-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],parent=bind(source_cohorts.REG),
        question='Do the fixed capacity/support models differ across source regions, and how do those differences relate to training prevalence and actual positive supervision?',
        roster='Both spaces; all four initial full-horizon2D cells; same4096 dev queries and clean1M references. Exposed exploratory analysis, not new confirmation. No model selection.',
        strata='All64 previously calibration-defined geometric regions, scored with at least30 dev queries; preserve smaller-region counts as unresolved. Additional common quartile strata use calibration-query distance to its source centroid and the calibration-weighted1M training prevalence of the assigned region. Thresholds use source geometry/counts only. Centroid distance is not nearest-support distance.',
        uncertainty='2000 global family-bootstrap resamples with seed271028, shared across all models and strata. Recompute each region mean and the equal-region mean on the fixed sufficiently populated region set in each resample. Report missing-region resamples if any. Natural and equal-region estimands remain distinct; intervals are conditional, exploratory and not simultaneous.',
        supervision='Exact training row/family counts and actual positive-anchor/positive-target event totals per region from each retained final exposure histogram. Pair events and distinct examples are separate.',
        examples='An adverse illustrative region has at least30 queries and baseline1M-small mean B15 below half that baseline natural dev mean. This is an exploratory example rule, not a significance gate. For every such region choose the query nearest its baseline median B15, breaking ties by stable ID. Keep that identical query under all four models, with complete weighted source targets, map-top15 IDs, rank intervals, coordinates and source-excess diagnostics. No example prevalence estimate or semantic claim.',
        limits='These source-geometric observational profiles do not execute fixed-size coverage-policy or leave-group-out interventions, do not identify a causal sampling effect and do not certify extremely rare semantic groups. No fit, new data, representation change or promotion.',
        resources=dict(jobs=2,each_wall_bound_seconds=1200,threads=2,host_gib=6,disk_gib=.03,gpu_hours=0)))
    for ds in ['openalex','monet']:
        ps=[contrasts.score_path(ds,n,w,650874,'clean',1000000) for n,w in CELLS]
        enqueue(spec('19-cohort-profiles-'+ds,MODULE+'.cohort_profiles',['run',ds],threads=2,memory=6,seconds=1200,disk=.03,
            outputs=[ROOT/'reports'/f'cohort-profiles-{ds}-v1.json'],card='U5',experiment='UC-U5-observational-cohort-profiles-v1',registration=REG,sources=files,category='diagnostic'),
            [dict(path=str(p),status='complete') for p in ps]+[dict(path=str(ROOT/'data'/ds/'source-regions-v1/complete.json'),status='complete')])


def bootstrap(values,families,groups,macro_groups,replicates=2000):
    values=np.asarray(values,np.float64);_,fam=np.unique(families,return_inverse=True);units=int(fam.max())+1;nf=values.shape[1]
    sums=np.zeros((units,nf));np.add.at(sums,fam,values);counts=np.bincount(fam,minlength=units)
    prepared={}
    for name,ix in groups.items():
        ff,inv=np.unique(fam[ix],return_inverse=True);ss=np.zeros((len(ff),nf));np.add.at(ss,inv,values[ix]);cc=np.bincount(inv,minlength=len(ff))
        prepared[name]=(ff,ss,cc)
    rng=np.random.default_rng(271028);draws={name:[] for name in ['natural','equal_region',*groups]}
    for start in range(0,replicates,50):
        indices=rng.integers(0,units,(min(50,replicates-start),units));weights=np.asarray([np.bincount(v,minlength=units) for v in indices],np.float64)
        draws['natural'].append((weights@sums)/(weights@counts)[:,None]);chunk={}
        for name,(ff,ss,cc) in prepared.items():
            local=weights[:,ff];den=local@cc
            chunk[name]=np.divide(local@ss,den[:,None],out=np.full((len(weights),nf),np.nan),where=den[:,None]>0)
            draws[name].append(chunk[name])
        draws['equal_region'].append(np.mean(np.stack([chunk[k] for k in macro_groups]),axis=0))
    return {k:np.concatenate(v) for k,v in draws.items()}


def qualify():
    rng=np.random.default_rng(123);families=np.repeat(np.arange(32),2);x=rng.normal(size=(64,3));x[:,0]=1
    # Each family crosses both synthetic regions; one shared family resample
    # must preserve that dependence and the ordinary natural bootstrap.
    groups={'region_0':np.arange(0,64,2),'region_1':np.arange(1,64,2)}
    b=bootstrap(x,families,groups,list(groups),replicates=200);oracle=profiles.mean_intervals(x,families,replicates=200)
    np.testing.assert_allclose(np.quantile(b['natural'],[.025,.975],axis=0).T,oracle['ci95_percentile'],atol=1e-12,rtol=0)
    np.testing.assert_allclose(b['equal_region'][:,0],1,atol=0,rtol=0)
    return dict(natural_matches_independent_existing_family_bootstrap=True,cross_region_family_dependence_preserved=True,equal_region_constant_control=True)


def estimate(point,draws):
    valid=np.isfinite(draws).all(1);assert valid.sum()>=.95*len(draws),'Too many unsupported bootstrap draws'
    return dict(mean=np.asarray(point).tolist(),ci95_percentile=np.quantile(draws[valid],[.025,.975],axis=0).T.tolist(),valid_replicates=int(valid.sum()),missing_region_replicates=int((~valid).sum()))


def run(ds):
    from threadpoolctl import threadpool_limits
    t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    qualification=qualify();paths=[contrasts.score_path(ds,n,w,650874,'clean',1000000) for n,w in CELLS];records,arrays=contrasts.loaded(paths)
    erp=ROOT/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']));base=arrays[0]
    lo,hi=er['query_ranges']['dev'];ix=np.flatnonzero((base['query_pack_positions']>=lo)&(base['query_pack_positions']<hi));pos=base['query_pack_positions'][ix];assert len(ix)==4096
    crp=ROOT/'data'/ds/'source-regions-v1/complete.json';cr=read(crp);c=np.load(checked(cr['artifacts']));regions=c['query_labels'][pos]
    data=np.concatenate([np.column_stack([a['recall'][ix],(a['recall'][ix]==0).astype(float),a['top15_source_distance_excess'][ix].mean(1)]) for a in arrays],axis=1)
    assert data.shape==(4096,4*len(FEATURES)) and list(base['budget_labels'])==BUDGETS
    region_counts=np.bincount(regions,minlength=64);groups={f'region_{k}':np.flatnonzero(regions==k) for k in range(64) if region_counts[k]>=30};macro=list(groups)
    cal=np.arange(*er['query_ranges']['calibration']);prevalence=np.asarray(cr['source_region_counts']['1000000']['records'])/1000000
    thresholds={};bin_labels={}
    for name,calx,devx in [('centroid_distance',np.sqrt(c['query_squared_distance'][cal]),np.sqrt(c['query_squared_distance'][pos])),
                          ('baseline_region_prevalence',prevalence[c['query_labels'][cal]],prevalence[regions])]:
        cuts=np.quantile(calx,[.25,.5,.75]);thresholds[name]=cuts.tolist();lab=np.searchsorted(cuts,devx,side='right');bin_labels[name]=lab
        for k in range(4):
            take=np.flatnonzero(lab==k)
            if len(take)>=30:groups[f'{name}_{k}']=take
    with threadpool_limits(limits=2):draws=bootstrap(data,q['families'][pos],groups,macro)
    points={name:data[ind].mean(0) for name,ind in groups.items()};points['natural']=data.mean(0);points['equal_region']=np.mean([points[k] for k in macro],axis=0)
    estimates={name:estimate(point,draws[name]) for name,point in points.items()}
    paired={}
    for name,v in estimates.items():
        d=draws[name].reshape(2000,4,len(FEATURES));point=np.asarray(v['mean']).reshape(4,len(FEATURES));pairs={}
        for label,coef in contrasts.CONTRASTS.items():
            z=np.einsum('c,bcf->bf',coef,d);p=np.einsum('c,cf->f',coef,point);pairs[label]=estimate(p,z)
        paired[name]=pairs
    support={};map_queries=[]
    for (n,w),profile in zip(CELLS,records):
        fit=read(checked(profile['fit']));e=np.load(checked(fit['exposure_counts']));labels=c['training_labels'][:n]
        support[f'n{n}-w{w}']=dict(training_rows=cr['source_region_counts'][str(n)]['records'],training_families=cr['source_region_counts'][str(n)]['families'],
            positive_anchor_events=np.bincount(labels,weights=e['positive_anchor'],minlength=64).astype(np.int64).tolist(),
            positive_target_events=np.bincount(labels,weights=e['positive_target'],minlength=64).astype(np.int64).tolist(),fit=profile['fit'])
        pr=read(checked(profile['projection']));model=pr['models'][f'w{w}-u650874'];map_queries.append(np.load(checked(model['coordinates']['queries'])))
    adverse=[k for k in range(64) if f'region_{k}' in estimates and estimates[f'region_{k}']['mean'][0]<.5*estimates['natural']['mean'][0]]
    source=sources.Source(ds);refids=source.role('reference_clean',1000000).ids;examples=[]
    for region in adverse:
        members=groups[f'region_{region}'];rec=arrays[0]['recall'][ix[members],0];median=float(np.median(rec));order=np.lexsort((q['ids'][pos[members]],np.abs(rec-median)));local=int(members[order[0]]);row=int(ix[local]);pack=int(pos[local]);a,b=base['truth_offsets'][row:row+2]
        models={}
        for (n,w),arr,z in zip(CELLS,arrays,map_queries):
            models[f'n{n}-w{w}']=dict(recall=arr['recall'][row].tolist(),map_coordinates=z[pack].tolist(),map_top15_ids=refids[arr['map_top15_reference_positions'][row]].tolist(),
                top15_source_excess=arr['top15_source_distance_excess'][row].tolist(),source_target_rank_strictly_closer=arr['rank_strictly_closer'][a:b].tolist(),source_target_rank_tie_count=arr['rank_tie_count'][a:b].tolist())
        examples.append(dict(region=int(region),query_id=int(q['ids'][pack]),query_family=int(q['families'][pack]),query_pack_position=pack,
            baseline_region_median_B15=median,source_target_ids=base['truth_ids'][a:b].tolist(),source_target_weights=base['truth_weights'][a:b].tolist(),models=models,
            interpretation='Representative exposed-development geometric failure illustration, not a prevalence estimate or semantic label.'))
    source.close();rows=[]
    for region in range(64):
        label=f'region_{region}';point=estimates.get(label)
        for j,(n,w) in enumerate(CELLS):
            row=dict(dataset=ds,region=region,queries=int(region_counts[region]),status='scored' if point else 'fewer_than30_queries',training_rows=n,width=w,
                supervised_region_rows=support[f'n{n}-w{w}']['training_rows'][region],supervised_region_families=support[f'n{n}-w{w}']['training_families'][region],
                positive_anchor_events=support[f'n{n}-w{w}']['positive_anchor_events'][region],positive_target_events=support[f'n{n}-w{w}']['positive_target_events'][region])
            for k,budget in enumerate(BUDGETS):
                index=j*len(FEATURES)+k;row[budget]=point['mean'][index] if point else None;row[budget+'_ci95_low']=point['ci95_percentile'][index][0] if point else None;row[budget+'_ci95_high']=point['ci95_percentile'][index][1] if point else None
            rows.append(row)
    csvp=DOCS/f'cohort-profile-{ds}.csv'
    with csvp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    out=ROOT/'data'/ds/'cohort-profiles-v1';out.mkdir(exist_ok=True);arr=out/'paired-query-features.npz';np.savez_compressed(arr,query_ids=q['ids'][pos],families=q['families'][pos],regions=regions,values=data,**bin_labels)
    immutable(ROOT/'reports'/f'cohort-profiles-{ds}-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,profiles=[bind(p) for p in paths],source_regions=bind(crp),evaluation=bind(erp),
        cells=CELLS,features_per_model=FEATURES,query_counts_by_region=region_counts.tolist(),supported_regions=[int(k.split('_')[-1]) for k in macro],supported_query_fraction=float(sum(len(groups[k]) for k in macro)/4096),
        source_only_thresholds=thresholds,estimates=estimates,paired_contrasts=paired,supervision=support,failure_examples=examples,per_query=bind(arr),portable_table=bind(csvp),qualification=qualification,
        uncertainty='2000 shared global query-family resamples; each supported region mean and equal-region mean recomputed. Fixed fits, regions and supported-region set; not draw/fit uncertainty or simultaneous inference.',
        validity='Matched query/source-target/budget identities and qualified family resampling. Training count and exposure histograms remain separate.',mechanism='Observational coverage/geometry associations and conditional model contrasts; causal sampling and withheld-group interventions remain unrun.',
        utility='Natural and equal-region quality plus fixed cross-model failure illustrations; no semantic-group sufficiency claim.',promotion='Not assessed.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
