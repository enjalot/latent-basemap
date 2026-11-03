"""Prospective8M checks of descriptive nested-reference scaling models."""
from .common import *
from .stage_benchmarks import job
from experiments.openalex_windows_20261024.scale_readout import load,array
from experiments.tile_zoom_round2_20261022.sources import catalog
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np
import sys

METHOD='querygeometry_source15_r1'
ARMS=['cold1000','cold1000-fermi-u65536']


def score_path(n,arm):
    label=str(n//1000000)+'m';prefix='-projection' if n<4000000 else ''
    return ROOT/'scores'/f'reference{label}{prefix}-N2-fixed512-{arm}-s42'/METHOD/f'projection-{n}'/'summary.json'


def models(means):
    """Three ordered scales at1M,2M,4M; forecast8M without fitting its outcome."""
    means=np.asarray(means,np.float64);assert means.shape[-2]==3 and (means>0).all()
    x=np.array([0.,1.,2.]);design=np.column_stack([np.ones(3),x]);inverse=np.linalg.pinv(design)
    linear=np.einsum('ij,...jk->...ik',inverse,means)
    logfit=np.einsum('ij,...jk->...ik',inverse,np.log(means))
    forecast=linear[...,0,:]+3*linear[...,1,:]
    power=np.exp(logfit[...,0,:]+3*logfit[...,1,:])
    return dict(linear_slope_per_doubling=linear[...,1,:],linear_prediction_unbounded=forecast,
        linear_prediction_bounded=np.clip(forecast,0,1),power_exponent=logfit[...,1,:]/np.log(2),
        power_prediction_unbounded=power,power_prediction_bounded=np.clip(power,0,1),
        adjacent_doubling_changes=np.diff(means,axis=-2),
        linear_residuals=means-np.einsum('ij,...jk->...ik',design,linear),
        log_power_residuals=np.log(means)-np.einsum('ij,...jk->...ik',design,logfit))


def draws(values,groups):
    # values: scale,query,budget. Reuse identical family draws at every scale.
    _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True);m=len(counts)
    sums=np.stack([[np.bincount(inverse,weights=v[:,j],minlength=m) for j in range(v.shape[1])] for v in values])
    random=np.random.default_rng(20261019);out=[]
    for start in range(0,2000,100):
        chosen=random.integers(0,m,size=(min(100,2000-start),m));den=counts[chosen].sum(axis=1)
        out.append((sums[:,:,chosen].sum(axis=-1)/den).transpose(2,0,1))
    return np.concatenate(out)


def forecast():
    rp=ROOT/'registrations/nested-reference-forecast-v1.json';reg=read(rp)
    # The8M score producers are explicitly gated on this completed forecast.
    assert not any(score_path(8000000,arm).exists() for arm in ARMS)
    groups=array(catalog()['openalex-denseon']['query_roles']['dev_queries']['groups'])
    records=[];common_q=None
    for arm in ARMS:
        values=[];sources=[];last_ids=last_owner=None
        for n in [1000000,2000000,4000000]:
            sp=score_path(n,arm);s,a=load(sp);fit=read(s['identity']['fit']['path']);p=read(fit['partition']['path'])
            assert s['reference_count']==fit['reference_count']==fit['fitted_rows']==n
            assert fit['reference_role']=='proj_8m' and not fit['query_interactions']
            assert p['realized_leaves']==512
            ids=array(p['ids'])[:n];owners=array(p['owner'])[:n]
            if last_ids is not None:
                np.testing.assert_array_equal(ids[:len(last_ids)],last_ids)
                np.testing.assert_array_equal(owners[:len(last_owner)],last_owner)
            last_ids,last_owner=ids,owners
            if common_q is None:common_q=s['identity']['query_ids_sha256']
            assert s['identity']['query_ids_sha256']==common_q
            if 'fermi' in arm:assert fit['anchor_passes']==4.194304 and fit['steps']==65536
            values.append(a['recall']);sources.append(bind(sp))
        values=np.stack(values);means=values.mean(axis=1);m=models(means);sample=models(draws(values,groups))
        records.append(dict(arm=arm,counts=[1000000,2000000,4000000],sources=sources,means=means.tolist(),
            models={k:v.tolist() for k,v in m.items()},bootstrap_ci95={k:np.quantile(v,[.025,.975],axis=0).tolist() for k,v in sample.items()},
            zero_fraction=(values==0).mean(axis=1).tolist(),
            quantiles=np.quantile(values,[.05,.5,.95],axis=1).tolist()))
    out=ROOT/'reports/nested-reference-forecast-v1.json'
    immutable(out,dict(status='complete',records=records,budget_labels=a['budget_labels'].tolist(),
        query_ids_sha256=common_q,registration=bind(rp),forecast_reference_count=8000000,
        new8m_scores_exist_before_forecast=False,new8m_score_content_read=False,
        source_support_rows=2000000,owners=512,source=bind(Path(__file__)),completed_utc=now(),
        interpretation='Two-parameter descriptions over three scales, not evidence for a universal power law. Bootstrap intervals reflect sampled query families, not optimizer seeds, dataset shifts or model-form uncertainty. Clipped predictions are bounded summaries; unbounded predictions and residuals are retained.'))


def validate():
    fp=ROOT/'reports/nested-reference-forecast-v1.json';f=read(fp)
    groups=array(catalog()['openalex-denseon']['query_roles']['dev_queries']['groups']);records=[]
    for predicted in f['records']:
        arm=predicted['arm'];sp=score_path(8000000,arm);s,a=load(sp)
        assert s['completed_utc']>f['completed_utc'] and s['identity']['query_ids_sha256']==f['query_ids_sha256']
        small=[load(score_path(n,arm))[1]['recall'] for n in [1000000,2000000,4000000]]
        values=np.stack([*small,a['recall']]);means=values.mean(axis=1);bs=draws(values,groups)
        pred=models(bs[:,:3]);errors={}
        for kind in ['linear','power']:
            p=np.asarray(predicted['models'][kind+'_prediction_bounded']);err=means[3]-p
            booterr=bs[:,3]-pred[kind+'_prediction_bounded']
            errors[kind]=dict(prediction=p.tolist(),observed_minus_predicted=err.tolist(),
                paired_bootstrap_ci95=np.quantile(booterr,[.025,.975],axis=0).tolist())
        adjacent=values[3]-values[2]
        records.append(dict(arm=arm,observed_score=bind(sp),observed_means=means[3].tolist(),forecast_errors=errors,
            four_to_eight_million_change=adjacent.mean(axis=0).tolist(),
            four_to_eight_ci95=[bootstrap(adjacent[:,j],groups).tolist() for j in range(6)],
            zero_fraction=(a['recall']==0).mean(axis=0).tolist()))
    write(ROOT/'reports/nested-reference-forecast-check-v1.json',dict(status='complete',forecast=bind(fp),records=records,
        heldout_scale='8M outcomes generated after frozen1M/2M/4M predictions; same public dev query identities, not a sealed query holdout.',
        source=bind(Path(__file__)),completed_utc=now()))


def stage():
    # Algebraic fixtures detect transposed scale axes and a biased slope/forecast.
    x=np.arange(3);linear=.6-.05*x[:,None]+np.arange(6)[None,:]*.01
    m=models(linear);np.testing.assert_allclose(m['linear_prediction_unbounded'],.45+np.arange(6)*.01,atol=1e-15)
    power=.6*2**(-.2*x[:,None])*np.ones((1,6));m=models(power)
    np.testing.assert_allclose(m['power_exponent'],-.2,atol=1e-15)
    np.testing.assert_allclose(m['power_prediction_unbounded'],.6*8**-.2,atol=1e-15)
    fixture=np.arange(3*8*6).reshape(3,8,6)/100+1;testgroups=np.repeat(np.arange(4),2);d=draws(fixture,testgroups)
    np.testing.assert_allclose(np.quantile(d[:,0,0],[.025,.975]),bootstrap(fixture[0,:,0],testgroups),atol=1e-15)
    forecast_path=ROOT/'reports/nested-reference-forecast-v1.json';revisions=[]
    for prefix in ['r02-8m-cold1000','r02-8m-occupancy']:
        for method in ['micro_source10','queryfermi_source10',METHOD]:
            oldid=prefix+'-score-'+method;ident=oldid+'-after-forecast-v2'
            assert not (ROOT/'jobs'/oldid/'state.json').exists()
            old=read(ROOT/'specs'/(oldid+'.job.json'));q=read(ROOT/'queue'/(oldid+'.json'))
            immutable(ROOT/'queue-cancelled'/(oldid+'.json'),dict(reason='Generate8M scores only after prospective nested-scale forecast.',successor=ident))
            job(ident,old['argv'],gpu=True,seconds=old['seconds'],threads=old['threads'],memory=old['memory_gib'],disk=old['disk_gib'],
                outputs=old.get('expected_outputs',[]),dependencies=[*q['dependencies'],forecast_path],priority=q['priority'])
            revisions.append(dict(original=oldid,successor=ident))
    rp=ROOT/'registrations/nested-reference-forecast-v1.json'
    immutable(rp,dict(status='registered',parent_registration=bind(ROOT/'registrations/nested-reference-scaling-v1.json'),
        training_counts=[1000000,2000000,4000000],forecast_count=8000000,arms=ARMS,query_method=METHOD,
        models=['Linear recall versus log2(N/1M)','Power recall=a*(N/1M)^b from log mean recall'],
        uncertainty='2000 identical paired identity-family bootstrap draws,seed20261019; include covariance across scales.',
        score_job_revisions=revisions,qualification=dict(linear_known_slope=True,power_known_exponent=True,bootstrap_matches_original=True),
        source=bind(Path(__file__)),registered_utc=now()))
    deps=[score_path(n,arm) for n in [1000000,2000000,4000000] for arm in ARMS]
    job('nested-reference-prospective-8m-forecast',[PYTHON,'-m',MODULE+'.reference_scaling','forecast'],
        seconds=300,threads=2,memory=6,disk=.02,outputs=[forecast_path],dependencies=deps,priority=25)
    out=ROOT/'reports/nested-reference-forecast-check-v1.json'
    job('nested-reference-prospective-8m-check',[PYTHON,'-m',MODULE+'.reference_scaling','validate'],
        seconds=300,threads=2,memory=6,disk=.02,outputs=[out],dependencies=[forecast_path,*[score_path(8000000,arm) for arm in ARMS]],priority=27)


if __name__=='__main__':{'stage':stage,'forecast':forecast,'validate':validate}[sys.argv[1]]()
