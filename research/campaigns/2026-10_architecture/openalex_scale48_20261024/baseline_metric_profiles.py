"""Add exact budget curves to all50 identity-validated public baselines."""
from .common import *
from .metric_profiles import recall_at
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import numpy as np
import sys


REG=ROOT/'registrations/baseline-metric-profiles-v1.json'


def output(key):
    return ROOT/'reports/metric-profiles/baseline-heldout'/key/'profile.json'


def run(key):
    rp=ROOT/'reports/baseline-validated'/(key+'.json');r=read(rp)
    assert r['status']=='passed' and not r['failures'] and not r['protected_roles_opened']
    assert r['all_six_budget_arithmetic_replayed'] and r['fit_and_both_coordinate_hashes_match_reviewed_catalog']
    assert bind(r['score']['path'])==r['score']
    qual=ROOT/'reports/metric-profile-qualification-v1.json';q=read(qual)
    assert q['status']=='passed' and q['core']==bind(Path(__file__).with_name('metric_profiles.py'))
    keys=['truth_offsets','truth_weights','rank_strictly_closer','rank_tie_count','eligible_reference_count',
        'full_reference_count_after_self_exclusion','requested_budget','recall','coverage']
    arrays={}
    for k in keys:
        b=r['arrays'][k];assert bind(b['path'])==b;arrays[k]=np.load(b['path'])
    replay=recall_at(arrays,arrays['requested_budget'])
    np.testing.assert_allclose(replay,arrays['recall'],rtol=0,atol=2e-15)
    np.testing.assert_allclose(replay.mean(axis=0),r['retrieval']['means'],rtol=0,atol=1e-14)
    absolute=np.unique(np.r_[np.rint(np.geomspace(15,2000,65)).astype(np.int64),15,250,2000])
    fractions=np.unique(np.r_[np.geomspace(.0001,.01,65),.0001,.001,.01])
    requests=np.floor(arrays['full_reference_count_after_self_exclusion'][:,None]*fractions[None,:]+.5).astype(np.int64)
    acurve=recall_at(arrays,absolute);fcurve=recall_at(arrays,requests)
    assert (np.diff(acurve,axis=1)>=-1e-14).all() and (np.diff(fcurve,axis=1)>=-1e-14).all()
    auc=np.column_stack([np.trapezoid(acurve,np.log(absolute),axis=1)/np.log(2000/15),
        np.trapezoid(fcurve,np.log(fractions),axis=1)/np.log(.01/.0001)])
    assert ((auc>=0)&(auc<=1+1e-12)).all()
    out=output(key);assert not out.exists();out.parent.mkdir(parents=True,exist_ok=True)
    ap=out.with_suffix('.per_query_auc.npy');np.save(ap,auc)
    def describe(x):
        return dict(mean=x.mean(axis=0).tolist(),quantiles=np.quantile(x,[.05,.5,.95],axis=0).tolist(),zero_fraction=(x==0).mean(axis=0).tolist())
    write(out,dict(status='complete',summary=r['score'],validation=bind(rp),query_count=len(auc),
        identity=dict(dataset=r['dataset'],method=r['method'],training_rows=r['training_rows'],query_role='dev_queries',
            reference_panel='ref-heldout',reference_count=1000000,query_ids_sha256=r['query_identity'],reference_ids_set_sha256=r['reference_identity'],fit=r['fit']),
        primary_six_budget_replay=True,absolute_budget_curve=dict(budgets=absolute.tolist(),**describe(acurve)),
        full_population_fraction_curve=dict(fractions=fractions.tolist(),**describe(fcurve)),
        log_budget_mean_recall=dict(labels=['absolute_B15_to_B2000','full_population_fraction_0.01pct_to_1pct'],
            means=auc.mean(axis=0).tolist(),per_query=bind(ap),quantiles=np.quantile(auc,[.05,.5,.95],axis=0).tolist()),
        source_neighbor_coverage=dict(mean=float(arrays['coverage'].mean()),zero_fraction=float((arrays['coverage']==0).mean())),
        definition='Same exact fractional-tie rank formula,65log-spaced requests plus mandatory endpoints,andlog-budget integrals as current campaign metric_profiles. No old centroid-purity calibration orprotected scores read.',
        qualification=bind(qual),registration=bind(REG),source=bind(Path(__file__)),completed_utc=now()))


def stage():
    catalog=ROOT/'registrations/public-baseline-heldout-catalog-v1.json'
    keys=sorted(c['key'] for c in read(catalog)['conditions']);assert len(keys)==50
    immutable(REG,dict(status='registered',catalog=bind(catalog),conditions=keys,
        contract='Extend the alreadyvalidated six-budget baseline scores to the same absolute andfull-population-fraction curves as new scores. Saved ranks andidentity-bound arrays only;no fitting ornew source distances.',
        metric_core=bind(Path(__file__).with_name('metric_profiles.py')),source=bind(Path(__file__)),registered_utc=now()))
    for key in keys:
        jid='baseline-metric-profile-'+key
        job(jid,[PYTHON,'-m',MODULE+'.baseline_metric_profiles','run',key],seconds=180,threads=1,memory=2,disk=.002,
            outputs=[output(key)],dependencies=[ROOT/'reports/baseline-validated'/(key+'.json'),REG],priority=94)
        validate(read(ROOT/'specs'/(jid+'.job.json')),read(ROOT/'campaign.json'))
    print('Historical matched budget curves queued',len(keys),flush=True)


if __name__=='__main__':
    {'stage':stage,'run':run}[sys.argv[1]](*sys.argv[2:])
