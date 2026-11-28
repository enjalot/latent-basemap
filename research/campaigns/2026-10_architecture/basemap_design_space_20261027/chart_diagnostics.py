"""Complete registered chart profile with paired seam uncertainty and turnover."""
from .common import *
from .jobs import enqueue,spec
import sys
import numpy as np

REG=ROOT/'registrations/chart-profile-diagnostic-v1.json'
OUT=ROOT/'reports/chart-profile-diagnostic-v1.json'


def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-P4-profile-diagnostic-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),report=bind(ROOT/'reports/chart-screen-v1.json'),
        preparation=bind(ROOT/'reports/chart-preparation-v1.json'),cohorts=bind(ROOT/'reports/p1-control-cohorts-v1.json'),
        parent=bind(ROOT/'scores/p1-v1/parent/summary.json'),
        purpose='Complete already registered turnover/seam profile without any new fit or changed gate. Relative reduction of agreement-versus-soft expert disagreement and paired boundary/interior recovery uncertainty use fixed frozen source-router boundary.',
        scope='Saved exposed1024-query outcomes, one fit seed;95% descriptive identity-family intervals. Seam units are norm of two tanh head outputs, before multiplying by shared residual bound. No physical seam/interaction claim.',
        stopping='One saved-array diagnostic, at most120s wall,2threads,0GPU,0.02GiB.'))
    enqueue(spec('chart-profile-diagnostic-v1',MODULE+'.chart_diagnostics',['run'],threads=2,memory=2,seconds=120,disk=.02,
        outputs=[OUT],card='P4',experiment='BDS-P4-profile-diagnostic-v1',registration=REG,
        sources=[__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('p1_evaluate.py')],category='screen_diagnostic'))


def run():
    from .p1_evaluate import bootstrap
    r=read(REG);checked(r['source']);d=read(checked(r['report']));pr=read(checked(r['preparation']))
    cohort=read(checked(r['cohorts']));groups=np.load(checked(cohort['arrays']['identity_components']))
    assert len(np.unique(groups))==len(groups)
    parent=np.load(checked(read(checked(r['parent']))['arrays']['map_top15_reference_ids']))
    values={};seams={};cohort_intervals={}
    for step in ['4096','8192']:
        overlap={};score={}
        for arm,profiles in d['profiles'].items():
            profile=profiles[step];top=np.load(checked(profile['arrays']['map_top15_reference_ids']))
            turnover=np.array([1-len(set(a)&set(b))/15 for a,b in zip(top,parent)])
            values[f'{arm}-{step}']=dict(mean=float(turnover.mean()),quantiles=np.quantile(turnover,[.5,.95,.99,1]).tolist())
            f=read(ROOT/'fits'/('p4-'+arm+'-v1')/'fit.json')
            overlap[arm]=np.load(checked(f['overlap_arrays'][step]));score[arm]=np.load(checked(profile['arrays']['recall']))
        boundary=overlap['soft'][:,0]<=pr['gap_quantiles'][2]
        for label,mask in [('all',np.ones(len(groups),bool)),('boundary',boundary),('interior',~boundary)]:
            a=overlap['agreement'][mask,2];b=overlap['soft'][mask,2]
            rng=np.random.default_rng(2026102743);ix=rng.integers(len(a),size=(10000,len(a)))
            ratio=1-a[ix].mean(1)/b[ix].mean(1)
            seams[f'{step}-{label}']=dict(queries=len(a),relative_reduction=float(1-a.mean()/b.mean()),ci95=np.quantile(ratio,[.025,.975]).tolist(),
                candidate_mean=float(a.mean()),control_mean=float(b.mean()))
            for cand,ctrl in [('soft','hard'),('agreement','soft')]:
                cohort_intervals[f'{step}-{label}-{cand}-minus-{ctrl}']=bootstrap(score[cand][mask]-score[ctrl][mask],groups[mask])
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),turnover=values,seams=seams,
        cohort_intervals=cohort_intervals,decisions=dict(validity='Frozen cohort and saved source-bound results only.',
            mechanism='Seam relative reduction and uncertainty; original10% margin unchanged.',utility='Original B15 primary intervals exclude.005 gains for this recipe and horizon.',promotion='not_assessed'),completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
