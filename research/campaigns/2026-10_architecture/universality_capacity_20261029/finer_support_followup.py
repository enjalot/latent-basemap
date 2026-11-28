"""Draft durable resource closure -> cache retirement -> whole-roster admission."""
from .common import *
from . import finer_support_register as science,finer_support as study,closed_support_retirement as cleanup,capacity_dimension
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
import shutil,sys

REG=ROOT/'registrations/operations-finer-support-followup-v1.json'
RETIRE_ADMISSION=ROOT/'audits/finer-support-retirement-admission-v1.json'
SCIENCE_ADMISSION=ROOT/'audits/finer-support-admission-v1.json'
RETIRE_JOB='08-finer-support-01-retire-admit-v1'
SCIENCE_JOB='08-finer-support-02-science-admit-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def job(name,action,output,paths):
    return spec(name,MODULE+'.finer_support_followup',[action],threads=2,memory=2,seconds=60,disk=.004,outputs=[output],card='shared',experiment='UC-B2-finer-support-followup-v1',registration=REG,sources=paths,category='preparation')


def register():
    assert not REG.exists() and not study.REG.exists() and not cleanup.REG.exists()
    parent_admission=ROOT/'audits/hierarchy-chart-capacity-work-admission-v1.json';a=read(parent_admission);assert a['status']=='complete'
    if a['admitted']:assert read(ROOT/'reports/hierarchy-chart-capacity-work-qualification-v1.json')['status']=='passed'
    _,_,inputs,paths=science.inputs();paths=list(dict.fromkeys([str(__file__),cleanup.__file__,cleanup.parent.__file__,*[str(RUNTIME/name) for name in ('completed_state_retirement.py','jobs.py','scheduler_v3.py','operational.py')],*paths]));drafts=[dict(id=name,seconds=60,threads=2,gpu=False) for name in (RETIRE_JOB,SCIENCE_JOB)]
    with admission_lock(ROOT):
        f=capacity_dimension.forecast(drafts);pending=[read(checked(read(p)['spec'])) for p in (ROOT/'queue').glob('*.json') if not (ROOT/'jobs'/p.stem/'receipt.json').exists()];actual=campaign_disk_used(ROOT)/GIB;peak=actual+sum(j['disk_gib'] for j in pending)+.008+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60 and shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        assert datetime.now(timezone.utc).timestamp()+160<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',created_utc=now(),experiment_id='UC-B2-finer-support-followup-v1',campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],planned_experiment=study.EXPERIMENT,planned_scientific_inputs=inputs,planned_scientific_stages=science.stages(),closed_chart_capacity_admission=bind(parent_admission),
            question='Does support change the value of the already tested finer64-window native3D atlas? The full fixed question, roles, gates and staged recipe are source-bound here before any new numerical outcome.',
            dependence='Wait for every currently unfinished job to have a terminal receipt. This closes resource/artifact consumers; no quality outcome selects the future roster. H23 admission failure still permits this independent architecture question after closure.',
            phases='First admit one verified H20 cache retirement only if its full forecast fits. Then, after its terminal successful receipt, register and enqueue the complete33-stage H24 roster only if every cap/floor/serial deadline check passes. No automatic retries or partial scientific roster.',
            preservation='Retirement retains exact1M reference prefixes, all query/alignment members, native fits/initializations/graphs and scientific profiles. Earlier retention links are explicitly resolved through the later ledger. No full payload is declared losslessly archived.',
            scientific_not_yet_admitted=True,preparation_forecast=dict(**f,actual_storage_gib=actual,new_retained_gib_bound=.008,prospective_storage_with_all_reservations_and_closeout_gib=peak),stopping='A failed closure/admission remains unresolved and records its reason. No further deadline or budget extension. Numerical recipe changes require a new identity.'))
        deps=[dict(path=str(ROOT/'jobs'/j['id']/'receipt.json')) for j in pending]
        enqueue(job(RETIRE_JOB,'retire',RETIRE_ADMISSION,paths),deps)
    print(json.dumps(dict(status='registered',operation=bind(REG),pending_terminal_dependencies=len(deps),preparation_bounds=f,storage_full_bound=peak),indent=2))


def retire():
    r=registry();_,_,inp,_=science.inputs();assert inp==r['planned_scientific_inputs'] and science.stages()==r['planned_scientific_stages']
    try:cleanup.register()
    except (AssertionError,OSError) as e:
        assert not cleanup.REG.exists(),'Partial retirement registration requires review; barrier prevents execution.'
        immutable(RETIRE_ADMISSION,dict(status='complete',admitted=False,scientific_status='unresolved',registration=bind(REG),reason=f'{type(e).__name__}: {e}',scope='No retirement or H24 numerical work admitted; no automatic retry.',completed_utc=now()));return
    paths=[b['path'] for b in r['sources']]
    with admission_lock(ROOT):
        enqueue(job(SCIENCE_JOB,'admit_science',SCIENCE_ADMISSION,paths),[dict(path=str(ROOT/'jobs'/cleanup.JOB/'receipt.json')),dict(path=str(cleanup.OUTPUT),status='complete')])
        immutable(RETIRE_ADMISSION,dict(status='complete',admitted=True,registration=bind(REG),retirement_registration=bind(cleanup.REG),next_admission_spec=bind(ROOT/'specs'/f'{SCIENCE_JOB}.job.json'),completed_utc=now()))


def admit_science():
    r=registry();_,_,inp,_=science.inputs();assert inp==r['planned_scientific_inputs'] and science.stages()==r['planned_scientific_stages']
    assert read(cleanup.OUTPUT)['status']=='complete'
    try:science.register()
    except (AssertionError,OSError) as e:
        assert not study.REG.exists(),'Partial scientific registration requires review; enrollment barrier prevents execution.'
        try:forecast=science.forecast()
        except (AssertionError,OSError) as problem:forecast=dict(unavailable_reason=f'{type(problem).__name__}: {problem}')
        immutable(SCIENCE_ADMISSION,dict(status='complete',admitted=False,scientific_status='unresolved',registration=bind(REG),reason=f'{type(e).__name__}: {e}',forecast=forecast,scope='No H24 numerical jobs admitted. Resource/deadline exhaustion is not scientific rejection; no automatic retry.',completed_utc=now()));return
    immutable(SCIENCE_ADMISSION,dict(status='complete',admitted=True,registration=bind(REG),scientific_registration=bind(study.REG),enrollment=bind(study.ENROLLED),completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]]()
