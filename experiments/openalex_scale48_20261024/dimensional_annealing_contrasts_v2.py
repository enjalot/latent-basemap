"""Prespecified auxiliary and support comparisons for the R28 roster."""
from .common import *
from . import dimensional_annealing_evaluation as evaluation
from . import reference_voxel_evaluation as inherited
from .queue_phase_v11 import injected
from .stage_benchmarks import job
import sys

REG=ROOT/'registrations/round28-auxiliary-contrasts-v2.json'
QUAL=ROOT/'reports/round28-auxiliary-contrasts-qualification-v2.json'
BASE=ROOT/'reports/dimensional-annealing-contrasts'


def validate():
    evaluation.validate();q=read(QUAL);r=read(REG)
    assert q['status']=='passed' and q['source']==r['source']==bind(Path(__file__))
    assert q['inherited_density_pair']==bind(inherited.__file__) and r['qualification']==bind(QUAL)


def comparisons(support,count):
    c=lambda arm:evaluation.case(support,count,arm)
    return [(f'support{support}m-ref{count//1000000}m-anneal-vs-abrupt',c('abrupt250'),c('anneal250'),True),
        *[(f'support{support}m-ref{count//1000000}m-{arm}-vs-extra',c('native250'),c(arm),False) for arm in ['abrupt250','anneal250']]]


def case_stub(case):
    return {key:case[key] for key in ['name','panel','support','count','arm','key']}


def register_pair(key,control,candidate,retrieval=True):
    rp=ROOT/'registrations/dimensional-annealing-contrasts'/(key+'.json')
    sp=[inherited.score_path(c,evaluation.PRIMARY) for c in [control,candidate]]
    output=BASE/(key+'-retrieval.json')
    immutable(rp,dict(status='registered',control=str(sp[0]),candidates={key:str(sp[1])},output=str(output),
        control_case=case_stub(control),candidate_case=case_stub(candidate),master=bind(REG),retrieval_required=retrieval))
    if retrieval:
        job('r28-extra-'+key+'-recall',[PYTHON,'-m',MODULE+'.reference_comparison',rp],
            seconds=300,threads=2,memory=6,disk=.02,outputs=[output],dependencies=[rp,*sp],priority=36)
    dp=[inherited.density_path(c) for c in [control,candidate]]
    job('r28-extra-'+key+'-density',[PYTHON,'-m',MODULE+'.dimensional_annealing_contrasts_v2','density',rp],
        seconds=600,threads=1,memory=3,disk=.01,outputs=[BASE/(key+'-density-comparison.json')],
        dependencies=[rp,*dp,QUAL],priority=36)


def density(path):
    validate();r=read(path);assert r['master']==bind(REG);key=Path(path).stem
    a=r['control_case'];b=dict(r['candidate_case'],key=key)
    def case(support,count,arm):return a if arm=='baseline' else b
    function=injected(inherited.density_pair,validate=validate,case=case,BASE=BASE,REG=REG,__file__=__file__)
    assert function.__code__ is inherited.density_pair.__code__
    function(b['support'],b['count'],b['arm'])


def initial():
    validate();r=read(evaluation.BASE/'initial-source-admission.json');assert r['registration']==bind(evaluation.REG)
    if r['source_gate_passed']:
        for key,a,b,retrieval in comparisons(2,1000000):register_pair(key,a,b,retrieval)
    immutable(BASE/'initial-staged.json',dict(status='complete',registration=bind(REG),
        source_gate_passed=r['source_gate_passed'],no_advancement_rule_change=True,completed_utc=now()))


def support_admit():
    validate();r=read(evaluation.TRANSFER);assert r['registration']==bind(evaluation.REG)
    if r['transfer_admitted']:
        job('r28-support-contrasts-install',[PYTHON,'-m',MODULE+'.dimensional_annealing_contrasts_v2','support_install'],
            seconds=180,threads=1,memory=2,disk=.05,outputs=[BASE/'support-installed.json'],
            dependencies=[evaluation.staged(s,n) for s,n in evaluation.experiment.CASES],priority=36)
    immutable(BASE/'support-admitted.json',dict(status='complete',registration=bind(REG),
        transfer_admitted=r['transfer_admitted'],completed_utc=now()))


def support_install():
    validate();assert read(evaluation.TRANSFER)['transfer_admitted']
    for count in [1000000,4000000]:
        for arm in evaluation.ARMS:
            register_pair(f'ref{count//1000000}m-{arm}-support4m-vs2m',
                evaluation.case(2,count,arm),evaluation.case(4,count,arm))
    for support,count in evaluation.experiment.CASES[1:]:
        for key,a,b,retrieval in comparisons(support,count):register_pair(key,a,b,retrieval)
    immutable(BASE/'support-installed.json',dict(status='complete',registration=bind(REG),
        support_pairs=8,all_cases_retain_anneal_abrupt_contrast=True,completed_utc=now()))


def qualify():
    evaluation.validate()
    rows=[comparisons(s,n) for s,n in evaluation.experiment.CASES]
    assert all(len(x)==3 and sum(t[-1] for t in x)==1 for x in rows)
    assert len({t[0] for x in rows for t in x})==12
    for group in rows:
        for key,a,b,retrieval in group:
            assert json.loads(json.dumps([case_stub(a),case_stub(b)]))==[case_stub(a),case_stub(b)]
    assert injected(inherited.density_pair).__code__ is inherited.density_pair.__code__
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),inherited_density_pair=bind(inherited.__file__),
        inherited_qualification=bind(inherited.QUAL),evaluation=bind(evaluation.REG),
        fixed_case_roster_validated=True,case_binding_JSON_roundtrips=True,unchanged_density_pair_code_object=True,
        earlier_unregistered_prototype=bind(Path(__file__).with_name("dimensional_annealing_contrasts.py")),
        no_new_numerical_estimator=True,no_query_outcome_read=True,completed_utc=now()))


def stage():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),evaluation=bind(evaluation.REG),
        comparisons='Within each admitted case, anneal250 minus abrupt250 retrieval and density; both candidates minus native250 density. After transfer, actual4M minus actual2M support for each of four maps at each fixed reference population, retaining all six retrieval budgets and paired density.',
        uncertainty='Existing pointwise identity-family retrieval and IID-anchor density draws; no new selection, gate or uncertainty model.',
        no_query_outcomes_read=True,registered_utc=now()))
    job('r28-extra-initial-admit',[PYTHON,'-m',MODULE+'.dimensional_annealing_contrasts_v2','initial'],
        seconds=180,threads=1,memory=2,disk=.05,outputs=[BASE/'initial-staged.json'],
        dependencies=[evaluation.BASE/'initial-source-admission.json',REG,QUAL],priority=36)
    job('r28-extra-support-admit',[PYTHON,'-m',MODULE+'.dimensional_annealing_contrasts_v2','support_admit'],
        seconds=180,threads=1,memory=2,disk=.05,outputs=[BASE/'support-admitted.json'],
        dependencies=[evaluation.TRANSFER,REG,QUAL],priority=36)
    print('R28 auxiliary and support contrasts registered behind their existing admission gates.',flush=True)


if __name__=='__main__':{'qualify':qualify,'stage':stage,'initial':initial,'density':density,
    'support_admit':support_admit,'support_install':support_install}[sys.argv[1]](*sys.argv[2:])
