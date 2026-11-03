"""Exposed-development mechanism analysis of coverage-selection tradeoffs."""
from .common import *
from .jobs import spec,enqueue
from experiments.universality_capacity_20261028 import profiles,contrasts
import numpy as np
import sys,time

REG=ROOT/'registrations/coverage-regional-exposure-diagnostic-v1.json'


def register():
    from .scheduler_v3 import charged_cpu_seconds,admission_lock
    sources=[__file__,profiles.__file__,contrasts.__file__]
    inputs={}
    for ds in ('monet','openalex'):
        fit=SECONDARY/'fits'/f'{ds}-coverage1000000-w1024-d2-s42/fit.json';v=read(fit)
        inputs[ds]=dict(fit=bind(fit),baseline_fit=v['cell']['baseline_fit'],selection=bind(ROOT/'data'/ds/'coverage-selection-v1.json'),
            regions=bind(PREV/'data'/ds/'source-regions-v1/complete.json'),evaluation=bind(PREV/'data'/ds/'evaluation-v1/complete.json'),
            paired_profile_path=str(ROOT/'contrasts'/f'{ds}-coverage1000000-w1024-d2-s42-u650874.json'))
    terminal=set();cpu=gpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        j=read(p.parent/'spec.json');v=read(p);terminal.add(j['id']);cpu+=charged_cpu_seconds(v,p.parent);gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'accounting').glob('*.json'):
        v=read(p)
        if 'cpu_seconds' in v:cpu+=v['cpu_seconds'];gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if j['id'] not in terminal:cpu+=(j['seconds']+20)*(j['threads']+1);gpu+=j['seconds']+20 if j['gpu'] else 0
    assert (cpu+1200)/3600<232 and gpu/3600<24
    immutable(REG,dict(status='registered',experiment_id='UC-B2-coverage-regional-exposure-v1',created_utc=now(),
        campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in sources],inputs=inputs,
        question='Does coverage selection redistribute actual training exposure in a way associated with the population-versus-region quality tradeoff?',
        motivation='MONET full population quality declined while the existing equal-eligible-region descriptive mean was nearzero. This diagnostic is explicitly chosen after that development result; no confirmation claim.',
        hypothesis='Reduced representation/exposure in common regions may accompany their losses, while increased exposure in less represented regions may improve them. Weak or reversed association leaves this explanation unsupported. Graph changes and optimization remain possible competing causes.',
        analysis='Use fixed inherited64 source regions and the same4096 development families. Report row shares and actual successful positive/negative endpoint-event shares for both fits, plus per-row exposure. Descriptive Spearman associations of log2 share ratio with B15/B250/B2000 region changes use only regions with>=30 devqueries and positive denominators; no pseudocounts, p-values or causal identification. Fixed ratio cohorts<=0.5,0.5to2,>=2 report paired profiles when>=30 queries. Equal-region intervals average stratified within-region family bootstrap means over the frozen eligible regions.',
        uncertainty='2000 stratified resamples, seed271030; unique one-query families verified. Eligible regions are fixed to the original>=30 rule. Conditional on fits/regions/queries; not region-population, seed/draw, simultaneous or causal uncertainty. Sparse omitted regions remain explicit.',
        stopping='One180second CPU stage per dataset, no new fit/target/roster/threshold tuning. No promotion gate or family rejection. Regional association can motivate a later separately registered exposure control.',
        forecast=dict(new_cpu_core_hours_bound=400*3/3600,new_gpu_stage_hours=0,new_disk_gib=.01,
            campaign_cpu_core_hours_full_enrolled_bound=(cpu+1200)/3600,campaign_gpu_stage_hours_full_enrolled_bound=gpu/3600)))
    for ds,v in inputs.items():
        card=read(ROOT/'specs'/f'11-fit-{ds}-coverage1000000-w1024-d2-s42.job.json')['card']
        j=spec('27-coverage-exposure-'+ds,MODULE+'.coverage_diagnostic',['run',ds],threads=2,memory=4,seconds=180,disk=.005,
            outputs=[ROOT/'reports'/f'coverage-regional-exposure-{ds}-v1.json'],card=card,experiment='UC-B2-coverage-regional-exposure-v1',registration=REG,sources=sources,category='diagnostic')
        enqueue(j,[dict(path=v['paired_profile_path'],status='complete')])
    print(json.dumps(read(REG)['forecast'],indent=2))


def run(ds):
    from scipy.stats import spearmanr
    start=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    inputs=r['inputs'][ds];selection=read(checked(inputs['selection']));region=read(checked(inputs['regions']))
    labels=np.load(checked(region['artifacts']));training=labels['training_labels'];positions=np.load(checked(selection['positions']))
    selected_labels=training[positions];random_labels=training[:1000000]
    assert np.array_equal(np.bincount(selected_labels,minlength=64),selection['region_counts_selected'])
    assert np.array_equal(np.bincount(random_labels,minlength=64),selection['region_counts_random'])
    fit_records=[read(checked(inputs[k])) for k in ('baseline_fit','fit')]
    assert all(v['successful_updates']==650874 and v['actual_n']==1000000 for v in fit_records)
    assert fit_records[0]['init_state_sha256']==fit_records[1]['init_state_sha256']
    exposure={};counts=np.stack([np.bincount(v,minlength=64) for v in (random_labels,selected_labels)])
    exposure['rows']=counts
    bindings=[]
    for index,(fit,lab) in enumerate(zip(fit_records,(random_labels,selected_labels))):
        binding=fit['exposure_counts'];bindings.append(binding);a=np.load(checked(binding))
        for key in a.files:
            v=a[key];assert len(v)==len(lab)
            assert int(v.sum())==fit['actual_positive_pair_events' if key.startswith('positive') else 'actual_negative_pair_events']
            if key not in exposure:exposure[key]=np.zeros((2,64),np.float64)
            exposure[key][index]=np.bincount(lab,weights=v,minlength=64)
    paired=read(inputs['paired_profile_path']);records,arrays=contrasts.loaded([checked(paired['before']),checked(paired['after'])])
    a,b=arrays;delta=contrasts.features(b)-contrasts.features(a)
    ev=read(checked(inputs['evaluation']));q=np.load(checked(ev['queries']));pos=a['query_pack_positions']
    lo,hi=ev['query_ranges']['dev'];ix=np.flatnonzero((pos>=lo)&(pos<hi));fam=q['families'][pos[ix]]
    assert len(ix)==len(np.unique(fam))==4096
    lab=labels['query_labels'][pos[ix]];d=delta[ix]
    eligible=np.array([k for k in range(64) if np.count_nonzero(lab==k)>=30],np.int64)
    assert set(map(str,eligible))==set(paired['source_regions'])
    region_delta=np.stack([d[lab==k].mean(0) for k in eligible])
    assert np.allclose(region_delta.mean(0),paired['equal_eligible_region_mean_change'],atol=1e-12,rtol=0)
    rng=np.random.default_rng(271030);boot=np.zeros((2000,d.shape[1]),np.float64)
    for k in eligible:
        values=d[lab==k]
        for begin in range(0,2000,100):
            sample=rng.integers(len(values),size=(min(100,2000-begin),len(values)))
            boot[begin:begin+len(sample)]+=values[sample].mean(1)/len(eligible)
    equal=dict(mean=region_delta.mean(0).tolist(),ci95_percentile=np.quantile(boot,[.025,.975],axis=0).T.tolist(),
        eligible_regions=eligible.tolist(),queries=int(np.isin(lab,eligible).sum()),omitted_queries=int((~np.isin(lab,eligible)).sum()),
        replicates=2000,seed=271030,scope=r['uncertainty'])
    region_records=[];associations={}
    for name,values in exposure.items():
        shares=values/values.sum(1,keepdims=True);valid=(shares[0]>0)&(shares[1]>0)
        logratio=np.full(64,np.nan);logratio[valid]=np.log2(shares[1,valid]/shares[0,valid])
        use=eligible[valid[eligible]];means=np.stack([d[lab==k].mean(0) for k in use])
        associations[name]=dict(regions=use.tolist(),spearman_vs_recall_change=[float(spearmanr(logratio[use],means[:,j]).statistic) if np.ptp(logratio[use])>0 and np.ptp(means[:,j])>0 else None for j in range(3)],
            scope='Descriptive across eligible fixed regions; no p-value, causal effect or independent-region inference.')
    for k in range(64):
        row=dict(region=k,queries=int(np.count_nonzero(lab==k)),eligible=bool(k in eligible),exposure={})
        for name,values in exposure.items():
            shares=values/values.sum(1,keepdims=True)
            row['exposure'][name]=dict(baseline_count=float(values[0,k]),selected_count=float(values[1,k]),baseline_share=float(shares[0,k]),selected_share=float(shares[1,k]),
                share_ratio=float(shares[1,k]/shares[0,k]) if shares[0,k]>0 else None,
                events_per_training_row=[float(values[i,k]/counts[i,k]) if counts[i,k]>0 else None for i in (0,1)])
        row['paired']=paired['source_regions'].get(str(k));region_records.append(row)
    ratio=np.divide(counts[1],counts[0],out=np.full(64,np.nan),where=counts[0]>0)
    masks=dict(underrepresented=ratio<=.5,similar=(ratio>.5)&(ratio<2),overrepresented=ratio>=2)
    cohorts={}
    for name,mask in masks.items():
        use=np.flatnonzero(mask[lab])
        cohorts[name]=dict(queries=len(use),regions=np.flatnonzero(mask).tolist(),paired=profiles.mean_intervals(d[use],fam[use]) if len(use)>=30 else None)
    immutable(ROOT/'reports'/f'coverage-regional-exposure-{ds}-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,inputs=inputs,
        paired_profile=bind(inputs['paired_profile_path']),exposure_bindings=bindings,regions=region_records,equal_region=equal,ratio_cohorts=cohorts,
        associations=associations,event_totals={key:values.sum(1).tolist() for key,values in exposure.items()},
        validity='Exact frozen region labels, selected positions, fit identities, event sums and paired query/truth identities verified. One query per family checked before stratified resampling.',
        mechanism='Associations identify an exposure-redistribution pattern, not its unique cause. Different selected points also change graph targets and source density; optimization is not held identical.',
        utility='Population and region-weighted quality tradeoffs, representation and actual work are reported separately.',promotion='Not assessed',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
