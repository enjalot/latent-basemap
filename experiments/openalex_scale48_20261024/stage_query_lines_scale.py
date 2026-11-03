"""Advance the frozen rank-region insertion rule only after its paired gate."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import sys


def run(count):
    n=int(count);assert n in [4000000,8000000];tag=str(n//1000000)+'m'
    evidence=ROOT/'reports'/('round04-query-lines-comparison-v1.json' if n==4000000 else 'round04-query-lines-4m-comparison-v1.json')
    comparison=read(evidence);assert comparison['status']=='complete'
    eligible=[x['name'] for x in comparison['records'] if x['selection_gate']];assert eligible
    predecessor=ROOT/'registrations/round04-query-lines-v1.json';prior=read(predecessor)
    parent=f'reference{tag}-N2-fixed512-cold1000-fermi-u65536-s42';fit=ROOT/'fits'/parent/'fit.json';f=read(fit)
    assert f['reference_count']==n and f['fitted_rows']==n and not f['query_interactions']
    rp=ROOT/'registrations'/f'round04-query-lines-{tag}-v1.json'
    registration=dict(prior,parent_name=parent,parent_fit=bind(fit),reference_count=n,
        predecessor=bind(predecessor),advancement_evidence=bind(evidence),eligible_prior_checkpoints=eligible,
        evaluation='Same frozen independent two-sweep query rule at larger fitted-reference count;all six global budgets,source excess,tile recall andpaired public-query-family intervals. Both checkpoints retained;references nevermove.',
        scaling_condition='Reference count grows with source support2M andoriginal512ownersfixed. This is not an actual4Mtraining-support experiment.',
        score_adapter=bind(Path(__file__).with_name('reference_query_extension_score_v2.py')),
        original_scorer=bind(Path(__file__).with_name('reference_query_extension_score.py')),
        source=bind(Path(__file__)),registered_utc=now())
    immutable(rp,registration)
    outputs=[ROOT/'placements'/parent/m/'dev_queries.00000000-4096.json' for m in prior['query_methods']]
    baseline=ROOT/'scores'/parent/'querygeometry_source15_r1'/f'projection-{n}/summary.json'
    prefix='r04-query-lines-'+tag
    job(prefix,[PYTHON,'-m',MODULE+'.query_lines',rp],seconds=3600,threads=4,memory=12,disk=.02,
        outputs=outputs,dependencies=[evidence,baseline],priority=38)
    scores={}
    for method,placement in zip(prior['query_methods'],outputs):
        score=ROOT/'scores'/parent/method/f'projection-{n}/summary.json';scores[method]=str(score)
        job(prefix+'-score-'+method,[PYTHON,'-m',MODULE+'.reference_query_extension_score_v2',rp,parent,method],
            gpu=True,seconds=300,threads=4,memory=16,disk=.03,outputs=[score],dependencies=[placement],priority=23)
        excess=ROOT/'reports/source-excess'/parent/(method+'.json')
        job(prefix+'-excess-'+method,[PYTHON,'-m',MODULE+'.source_excess',score,excess],seconds=300,threads=2,memory=8,
            disk=.01,outputs=[excess],dependencies=[score],priority=31)
        tile=ROOT/'tile-scores'/parent/method/f'projection-{n}/summary.json'
        job(prefix+'-tile-'+method,[PYTHON,'-m',MODULE+'.tile_retrieval',score],seconds=600,threads=4,memory=20 if n==8000000 else 12,
            disk=.03,outputs=[tile],dependencies=[score],priority=32)
    cr=ROOT/'registrations'/f'round04-query-lines-{tag}-comparison-v1.json';out=ROOT/'reports'/cr.name
    immutable(cr,dict(control=str(baseline),candidates=scores,output=str(out),parent_registration=bind(rp)))
    job(prefix+'-comparison',[PYTHON,'-m',MODULE+'.reference_comparison',cr],seconds=300,threads=2,memory=6,
        disk=.02,outputs=[out],dependencies=[baseline,*scores.values()],priority=30)
    for p in (ROOT/'queue').glob(prefix+'*.json'):validate(read(read(p)['job']['path']),read(ROOT/'campaign.json'))
    print('Query line search scale-up staged',n,eligible,flush=True)


if __name__=='__main__':run(sys.argv[1])
