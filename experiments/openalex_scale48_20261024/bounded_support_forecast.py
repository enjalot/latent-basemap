"""A bounded odds-power sensitivity model for the still-unseen 4M scores."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .benchmark_scaling import validated,models as original_models
from .baseline_catalog import load_arrays
from .reference_scaling import draws
import numpy as np
import sys


REG=ROOT/'registrations/benchmark-bounded-odds-forecast-v1.json'
QUAL=ROOT/'reports/benchmark-bounded-odds-qualification-v1.json'
COUNTS=np.array([524288.,2000000.])


def models(means):
    means=np.asarray(means,np.float64)
    assert means.shape[-2]==2 and np.isfinite(means).all() and ((means>0)&(means<1)).all()
    logits=np.log(means)-np.log1p(-means)
    slope=(logits[...,1,:]-logits[...,0,:])/np.log(COUNTS[1]/COUNTS[0])
    target=logits[...,1,:]+slope*np.log(4000000/COUNTS[1])
    prediction=np.exp(-np.logaddexp(0,-target))
    assert np.isfinite(prediction).all() and ((prediction>=0)&(prediction<=1)).all()
    return dict(log_odds_slope_per_log_support=slope,prediction=prediction)


def qualify():
    slope=np.array([-.4,-.1,0,.1,.4,1.2]);offset=np.array([-2,-1,0,1,2,-.5])
    logits=offset+np.log(COUNTS[:,None]/COUNTS[0])*slope
    values=1/(1+np.exp(-logits));r=models(values)
    np.testing.assert_allclose(r['log_odds_slope_per_log_support'],slope,atol=2e-15,rtol=0)
    target=1/(1+np.exp(-(offset+np.log(4000000/COUNTS[0])*slope)))
    np.testing.assert_allclose(r['prediction'],target,atol=2e-15,rtol=0)
    batch=models(np.stack([values,1-values]))['prediction']
    np.testing.assert_allclose(batch[0],target,atol=2e-15,rtol=0)
    np.testing.assert_allclose(batch[1],1-target,atol=2e-15,rtol=0)
    constant=np.full((2,6),.37);np.testing.assert_allclose(models(constant)['prediction'],.37,atol=1e-15,rtol=0)
    for bad in [np.zeros((2,6)),np.ones((2,6)),np.full((2,6),np.nan)]:
        try:models(bad)
        except AssertionError:pass
        else:raise AssertionError('Undefined endpoint model accepted')
    immutable(QUAL,dict(status='passed',known_log_odds_slopes=True,known_target=True,
        leading_draw_axis_preserved=True,score_complement_symmetry=True,no_change_limit=True,
        endpoints_and_nonfinite_rejected_without_pseudocount=True,source=bind(Path(__file__)),completed_utc=now()))


def register():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    original=ROOT/'registrations/benchmark-support-scaling-v1.json';roster=read(original)
    records=[]
    for condition in roster['conditions']:
        if len(condition['historical_scales'])!=2:continue
        dataset,method=condition['dataset'],condition['method']
        path=ROOT/'reports/benchmark-scaling-forecasts'/f'{dataset}-{method}.json';prior=read(path)
        assert prior['status']=='complete' and prior['scales']==COUNTS.astype(int).tolist()
        model=models(prior['means'])
        records.append(dict(dataset=dataset,method=method,historical_forecast=bind(path),
            historical_means=prior['means'],budget_labels=prior['budget_labels'],
            prediction=model['prediction'].tolist(),log_odds_slope_per_log_support=model['log_odds_slope_per_log_support'].tolist(),
            target_score=condition['four_million_score'],target_review=condition['four_million_review'],
            prior_scaling_check=str(ROOT/'reports/benchmark-support-scaling'/f'{dataset}-{method}.json'),
            prospective=not Path(condition['four_million_score']).exists(),target_values_read_by_registration=False))
    assert len(records)==24 and sum(r['prospective'] for r in records)==22
    immutable(REG,dict(status='registered',records=records,original_registration=bind(original),qualification=bind(QUAL),
        equation='logit(mean recall(N)) = a + b*log(N); exactly two parameters fitted from512K and2M means, then forecast4M.',
        motivation='The plan includes bounded/saturating alternatives. This sensitivity model is added after the Fineweb U2-d4M reversal; the original linear,power andno-change forecasts remain primary. The still-unseen22 conditions retain prospective labels; Fineweb U2-d andOpenAlex N2 are retrospective.',
        limits='Natural recall endpoints0/1 are fixed mathematical bounds,not fitted asymptotes. Two support sizes cannot identify a general saturation floor,ceiling or universal law. Canonical training exposure also changes with support. Intervals are conditional public-query-family resampling,not optimizer,model-form or post-selection uncertainty.',
        endpoints='No pseudocount or clipping. Undefined historical endpoint means would reject a point forecast. If any bootstrap draw hits an endpoint for a budget, its interval is unavailable and the count is retained; draws are not selectively dropped.',
        source=bind(Path(__file__)),protected_roles_opened=False,registered_utc=now()))
    for r in records:
        identifier='bounded-forecast-check-'+r['dataset']+'-'+r['method']
        output=ROOT/'reports/benchmark-bounded-odds-checks'/(r['dataset']+'-'+r['method']+'.json')
        job(identifier,[PYTHON,'-m',MODULE+'.bounded_support_forecast','check',r['dataset'],r['method']],
            seconds=300,threads=2,memory=6,disk=.01,outputs=[output],
            dependencies=[REG,r['prior_scaling_check'],r['target_score'],r['target_review']],priority=90)
        validate(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
    print('Registered24 bounded forecasts:22 prospective,2 retrospective; original forecasts retained')


def check(dataset,method):
    reg=read(REG);assert reg['source']==bind(Path(__file__))
    r=next(x for x in reg['records'] if (x['dataset'],x['method'])==(dataset,method))
    assert bind(r['historical_forecast']['path'])==r['historical_forecast']
    original=read(r['historical_forecast']['path']);prior=read(r['prior_scaling_check'])
    assert prior['status']=='complete' and prior['forecast']==r['historical_forecast']
    assert prior['four_million_score']==bind(r['target_score']) and prior['four_million_review']==bind(r['target_review'])
    md=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets'][dataset]
    assert bind(md['groups']['path'])==md['groups'];groups=np.load(md['groups']['path'])
    values=[]
    for count,b in zip(COUNTS.astype(int),original['source_validations']):
        path,validation,arrays=validated(dataset,method,int(count))
        assert bind(path)==b and validation['query_identity']==md['query_identity']
        values.append(arrays['recall'])
    summary=read(r['target_score']);arrays,_=load_arrays(r['target_score'],summary)
    assert summary['identity']['query_ids_sha256']==md['query_identity']
    assert arrays['budget_labels'].tolist()==r['budget_labels']
    values=np.stack([*values,arrays['recall']]);means=values.mean(axis=1)
    np.testing.assert_array_equal(means[:2],r['historical_means'])
    np.testing.assert_array_equal(means,prior['means'])
    np.testing.assert_array_equal(models(means[:2])['prediction'],r['prediction'])
    if r['prospective']:
        assert datetime.fromisoformat(summary['completed_utc'])>datetime.fromisoformat(reg['registered_utc'])
    samples=draws(values,groups);pred=np.asarray(r['prediction']);records=[]
    for j,label in enumerate(r['budget_labels']):
        historical=samples[:,:2,j:j+1]
        valid=np.all((historical>0)&(historical<1),axis=(1,2));valid_count=int(valid.sum())
        differences={k:dict(absolute_error_difference=float(abs(means[-1,j]-pred[j])-abs(means[-1,j]-original['models'][k+'_prediction_bounded'][j]))) for k in ['linear','power','unchanged']}
        item=dict(budget=label,prediction=float(pred[j]),observed=float(means[-1,j]),
            observed_minus_predicted=float(means[-1,j]-pred[j]),defined_bootstrap_draws=valid_count,
            total_bootstrap_draws=len(valid),original_model_comparisons=differences)
        if valid_count==len(valid):
            bp=models(historical)['prediction'][:,0];observed=samples[:,-1,j]
            item.update(prediction_ci95=np.quantile(bp,[.025,.975]).tolist(),
                error_ci95=np.quantile(observed-bp,[.025,.975]).tolist())
            old=original_models(historical)
            for kind in differences:
                errors=np.abs(observed-bp)-np.abs(observed-old[kind+'_prediction_bounded'][:,0])
                differences[kind]['paired_ci95']=np.quantile(errors,[.025,.975]).tolist()
        else:item.update(prediction_ci95=None,error_ci95=None,interval_status='unavailable_endpoint_bootstrap_draw')
        records.append(item)
    output=ROOT/'reports/benchmark-bounded-odds-checks'/(dataset+'-'+method+'.json')
    immutable(output,dict(status='complete',dataset=dataset,method=method,prospective=r['prospective'],
        registration=bind(REG),prior_scaling_check=bind(r['prior_scaling_check']),records=records,
        score=bind(r['target_score']),limits=reg['limits'],
        interpretation='Negative absolute-error difference favors the bounded model as a predictor,not the embedding as a map. Comparisons remain separate by recall/FFR budget and are pointwise exploratory intervals.',
        source=bind(Path(__file__)),completed_utc=now()))
    print(json.dumps(dict(dataset=dataset,method=method,prospective=r['prospective'],B15=records[0])))


if __name__=='__main__':
    {'qualify':qualify,'register':register,'check':check}[sys.argv[1]](*sys.argv[2:])
