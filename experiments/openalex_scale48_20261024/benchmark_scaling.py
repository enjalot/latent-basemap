"""Frozen4M predictions and matched-public-panel support-scaling diagnostics."""
from .common import *
from .stage_benchmarks import job
from .baseline_catalog import load_arrays,describe
from .reference_scaling import draws
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np
import sys


COUNTS=np.array([524288.,2000000.])


def models(means):
    means=np.asarray(means,np.float64);assert means.shape[-2]==2 and (means>0).all()
    interval=np.log2(COUNTS[1]/COUNTS[0]);distance=np.log2(4000000/COUNTS[1])
    slope=(means[...,1,:]-means[...,0,:])/interval
    exponent=np.log(means[...,1,:]/means[...,0,:])/np.log(COUNTS[1]/COUNTS[0])
    linear=means[...,1,:]+distance*slope
    power=means[...,1,:]*(4000000/COUNTS[1])**exponent
    return dict(linear_slope_per_doubling=slope,power_exponent=exponent,
        linear_prediction_unbounded=linear,linear_prediction_bounded=np.clip(linear,0,1),
        power_prediction_unbounded=power,power_prediction_bounded=np.clip(power,0,1),
        unchanged_prediction_bounded=means[...,1,:])


def validated(dataset,method,m):
    p=ROOT/'reports/baseline-validated'/f'{dataset}-{m}-{method}.json';v=read(p)
    assert v['status']=='passed' and not v['failures'];assert bind(v['score']['path'])==v['score']
    a={}
    for k,b in v['arrays'].items():assert bind(b['path'])==b;a[k]=np.load(b['path'])
    return p,v,a


def forecast(dataset,method):
    reg=ROOT/'registrations/benchmark-support-scaling-v1.json'
    c=next(v for v in read(reg)['conditions'] if v['dataset']==dataset and v['method']==method)
    assert c['historical_scales']==[524288,2000000]
    if c['prospective']:assert not Path(c['four_million_score']).exists()
    md=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets'][dataset]
    groups=np.load(md['groups']['path']);values=[];sources=[]
    for m in [524288,2000000]:
        p,v,a=validated(dataset,method,m);assert v['query_identity']==md['query_identity']
        if values:
            assert v['reference_identity']==reference_identity
            for k in ['truth_offsets','truth_ids','truth_weights']:np.testing.assert_array_equal(a[k],previous[k])
        reference_identity=v['reference_identity'];previous=a
        values.append(a['recall']);sources.append(bind(p))
    values=np.stack(values);means=values.mean(axis=1);model=models(means);samples=models(draws(values,groups))
    out=ROOT/'reports/benchmark-scaling-forecasts'/f'{dataset}-{method}.json'
    immutable(out,dict(status='complete',dataset=dataset,method=method,scales=[524288,2000000],target=4000000,
        reference_rows=1000000,query_rows=4096,query_identity=md['query_identity'],reference_identity=reference_identity,
        source_validations=sources,means=means.tolist(),budget_labels=a['budget_labels'].tolist(),
        models={k:v.tolist() for k,v in model.items()},
        bootstrap_ci95={k:np.quantile(v,[.025,.975],axis=0).tolist() for k,v in samples.items()},
        prospective=c['prospective'],target_outcome_read_by_forecast=False,registration=bind(reg),
        interpretation='Two-point descriptions with a no-change comparator. Fixed1M unseen references and query identities; training count varies. Canonical optimization exposure also changes with training size. No universal-law or fixed-compute claim.2000 paired identity-family draws quantify query sampling, not seed or model-form uncertainty.',
        source=bind(Path(__file__)),completed_utc=now()))
    print('FROZEN BENCHMARK FORECAST',dataset,method,model['linear_prediction_bounded'].tolist(),flush=True)


def check(dataset,method):
    registration=ROOT/'registrations/benchmark-support-scaling-v1.json';reg=read(registration)
    c=next(v for v in reg['conditions'] if v['dataset']==dataset and v['method']==method)
    md=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets'][dataset];groups=np.load(md['groups']['path'])
    values=[];validated_sources=[];excess=[]
    for n in c['historical_scales']:
        p,v,a=validated(dataset,method,n);assert v['query_identity']==md['query_identity']
        values.append(a['recall']);validated_sources.append(bind(p));excess.append(a['top15_source_distance_excess'].mean(axis=1))
    olda=a
    review_path=Path(c['four_million_review']);review=read(review_path)
    assert review['status']=='passed' and not review['failures']
    sp=Path(c['four_million_score']);s=read(sp);assert s['status']=='complete'
    assert any(v['summary']==bind(sp) for v in review['panels'])
    assert s['identity']['query_ids_sha256']==md['query_identity']
    assert s['identity']['reference_ids_set_sha256']==v['reference_identity']
    a,_=load_arrays(sp,s)
    for k in ['truth_offsets','truth_ids','truth_weights']:np.testing.assert_array_equal(a[k],olda[k])
    values.append(a['recall']);values=np.stack(values);means=values.mean(axis=1)
    excess.append(a['top15_source_distance_excess'].mean(axis=1));excess=np.stack(excess)
    samples=draws(values,groups);delta=values[-1]-values[-2]
    forecast_binding=None;forecast_errors={}
    if len(c['historical_scales'])==2:
        fp=ROOT/'reports/benchmark-scaling-forecasts'/f'{dataset}-{method}.json';f=read(fp);forecast_binding=bind(fp)
        if f['prospective']:assert s['completed_utc']>f['completed_utc']
        predicted=models(samples[:,:2])
        for kind in ['linear','power','unchanged']:
            estimate=np.asarray(f['models'][kind+'_prediction_bounded'])
            errors=samples[:,-1]-predicted[kind+'_prediction_bounded']
            forecast_errors[kind]=dict(prediction=estimate.tolist(),observed_minus_predicted=(means[-1]-estimate).tolist(),
                paired_ci95=np.quantile(errors,[.025,.975],axis=0).tolist())
    cohorts=[]
    for field,b in md['cohorts'].items():
        assert bind(b['path'])==b;labels=np.load(b['path'])
        for label in np.unique(labels):
            mask=labels==label;family_count=len(np.unique(groups[mask]));row=dict(field=field,label=str(label),queries=int(mask.sum()),
                families=family_count,supported=family_count>=30,means=values[:,mask].mean(axis=1).tolist(),
                four_million_minus_two_million=delta[mask].mean(axis=0).tolist(),zero_fraction=(values[:,mask]==0).mean(axis=1).tolist())
            if family_count>=30:row['paired_ci95']=[bootstrap(delta[mask,j],groups[mask]).tolist() for j in range(6)]
            cohorts.append(row)
    out=ROOT/'reports/benchmark-support-scaling'/f'{dataset}-{method}.json'
    write(out,dict(status='complete',dataset=dataset,method=method,scales=[*c['historical_scales'],4000000],
        reference_rows=1000000,query_rows=4096,budget_labels=a['budget_labels'].tolist(),means=means.tolist(),
        zero_fraction=(values==0).mean(axis=1).tolist(),quantiles=np.quantile(values,[.05,.5,.95],axis=1).tolist(),
        four_million_minus_two_million=delta.mean(axis=0).tolist(),paired_ci95=np.quantile(samples[:,-1]-samples[:,-2],[.025,.975],axis=0).tolist(),
        source_excess_means=excess.mean(axis=1).tolist(),source_excess_change=float((excess[-1]-excess[-2]).mean()),
        source_excess_change_ci95=bootstrap(excess[-1]-excess[-2],groups).tolist(),
        forecast=forecast_binding,forecast_errors=forecast_errors,cohorts=cohorts,
        historical_validations=validated_sources,four_million_score=bind(sp),four_million_review=bind(review_path),
        exact_source_truth_identical_across_scales=True,registration=bind(registration),
        limitations='Exploratory public-development comparisons; intervals are pointwise and not adjusted for selection or multiple cohorts. Density and compute are separate diagnostics. Actual support4M differs from fitted-reference4M experiments.',
        source=bind(Path(__file__)),completed_utc=now()))


def stage():
    x=np.log2(COUNTS/COUNTS[0]);fixture=.2+.03*x[:,None]+np.arange(6)[None,:]*.01
    m=models(fixture);np.testing.assert_allclose(m['linear_slope_per_doubling'],.03,atol=1e-15)
    np.testing.assert_allclose(m['linear_prediction_unbounded'],.2+.03*np.log2(4000000/COUNTS[0])+np.arange(6)*.01,atol=1e-15)
    fixture=.2*(COUNTS[:,None]/COUNTS[0])**.3*np.ones((1,6));m=models(fixture)
    np.testing.assert_allclose(m['power_exponent'],.3,atol=1e-15)
    np.testing.assert_allclose(m['power_prediction_unbounded'],.2*(4000000/COUNTS[0])**.3,atol=1e-15)
    catalog=read(ROOT/'registrations/public-baseline-heldout-catalog-v1.json');pairs=sorted({(v['dataset'],v['method']) for v in catalog['conditions']})
    entries=[];revisions=[]
    for ds,method in pairs:
        scales=sorted(v['training_rows'] for v in catalog['conditions'] if v['dataset']==ds and v['method']==method)
        sp=ROOT/'benchmark-scores'/ds/method/'dev_queries/ref-heldout/summary.json'
        review=ROOT/'reports/benchmark-score-reviews'/ds/(method+'.json')
        prospective=not sp.exists();assert prospective or (ds,method)==('openalex-denseon','N2')
        fp=ROOT/'reports/benchmark-scaling-forecasts'/f'{ds}-{method}.json'
        if len(scales)==2:
            deps=[ROOT/'reports/baseline-validated'/f'{ds}-{n}-{method}.json' for n in scales]
            job(f'baseline-forecast-{ds}-{method}',[PYTHON,'-m',MODULE+'.benchmark_scaling','forecast',ds,method],
                seconds=300,threads=1,memory=4,disk=.01,outputs=[fp],dependencies=deps,priority=29)
            if prospective:
                fitreview=str(ROOT/'benchmarks'/ds/'4m'/method/'review.json');matches=[]
                for p in (ROOT/'queue').glob('*.json'):
                    q=read(p)
                    if (ROOT/'queue-cancelled'/(q['id']+'.json')).exists():continue
                    old=read(q['job']['path'])
                    if fitreview in old.get('expected_outputs',[]):matches.append((q,old))
                assert len(matches)==1,(ds,method,matches)
                q,old=matches[0];ident=q['id'];assert not (ROOT/'jobs'/ident/'state.json').exists()
                successor=f'bench4m-{ds}-{method}-review-after-forecast-v3'
                immutable(ROOT/'queue-cancelled'/(ident+'.json'),dict(reason='Review4M fit only after frozen historical support-scaling forecast; score producers remain unchanged.',successor=successor))
                job(successor,old['argv'],seconds=old['seconds'],threads=old['threads'],memory=old['memory_gib'],disk=old['disk_gib'],
                    outputs=old['expected_outputs'],dependencies=[*q['dependencies'],fp],priority=q['priority'])
                revisions.append(dict(previous=ident,successor=successor))
        deps=[review,sp,*[ROOT/'reports/baseline-validated'/f'{ds}-{n}-{method}.json' for n in scales]]
        if len(scales)==2:deps.append(fp)
        out=ROOT/'reports/benchmark-support-scaling'/f'{ds}-{method}.json'
        job(f'baseline-scaling-check-{ds}-{method}',[PYTHON,'-m',MODULE+'.benchmark_scaling','check',ds,method],
            seconds=600,threads=2,memory=6,disk=.02,outputs=[out],dependencies=deps,priority=30)
        entries.append(dict(dataset=ds,method=method,historical_scales=scales,prospective=prospective and len(scales)==2,
            four_million_score=str(sp),four_million_review=str(review)))
    immutable(ROOT/'registrations/benchmark-support-scaling-v1.json',dict(status='registered',conditions=entries,
        fit_review_revisions=revisions,metadata=bind(ROOT/'registrations/public-dev-metadata-v1.json'),
        catalog=bind(ROOT/'registrations/public-baseline-heldout-catalog-v1.json'),
        models=['Linear recall versus log2 training rows','Power recall versus training rows','Unchanged2M recall'],
        frozen_reference_count=1000000,frozen_query_count=4096,family_bootstrap=dict(draws=2000,seed=20261019),
        qualification=dict(known_linear_slope=True,known_power_exponent=True),
        exceptions='OpenAlex4M N2 was already public and is retrospective. N3/U3-d have only2M historical support here: report paired2M-to4M changes without fitting a two-point forecast.',
        source=bind(Path(__file__)),registered_utc=now()))
    print('SUPPORT SCALING CONDITIONS',len(entries),'PROSPECTIVE',sum(c['prospective'] for c in entries),flush=True)


if __name__=='__main__':{'stage':stage,'forecast':forecast,'check':check}[sys.argv[1]](*sys.argv[2:])
