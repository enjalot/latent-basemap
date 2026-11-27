"""Durable consumer closure, verified retirement, then whole H25 admission."""
from .common import *
from . import chart_supervision_register as science,chart_supervision as study,closed_finer_support_retirement as cleanup,capacity_dimension
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
import shutil,sys

REG=ROOT/'registrations/operations-chart-supervision-followup-v1.json'
RETIRE_ADMISSION=ROOT/'audits/chart-supervision-retirement-admission-v1.json'
SCIENCE_ADMISSION=ROOT/'audits/chart-supervision-admission-v1.json'
RETIRE_JOB='08-chart-supervision-01-retire-admit-v1'
SCIENCE_JOB='08-chart-supervision-02-science-admit-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def job(name,action,output,paths):
    return spec(name,MODULE+'.chart_supervision_followup',[action],threads=2,memory=2,seconds=60,disk=.004,outputs=[output],card='shared',experiment='UC-B2-chart-supervision-followup-v1',registration=REG,sources=paths,category='preparation')


def register():
    assert not REG.exists() and not study.REG.exists() and not cleanup.REG.exists()
    pr,inputs,metadata,paths=science.inputs();paths=list(dict.fromkeys([__file__,cleanup.__file__,cleanup.parent.__file__,*[str(RUNTIME/name) for name in ('completed_state_retirement.py','jobs.py','scheduler_v3.py','operational.py')],*paths]));drafts=[dict(id=name,seconds=60,threads=2,gpu=False) for name in (RETIRE_JOB,SCIENCE_JOB)]
    with admission_lock(ROOT):
        f=capacity_dimension.forecast(drafts);pending=[read(checked(read(p)['spec'])) for p in (ROOT/'queue').glob('*.json') if not (ROOT/'jobs'/p.stem/'receipt.json').exists()];actual=campaign_disk_used(ROOT)/GIB;peak=actual+sum(j['disk_gib'] for j in pending)+.008+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60 and shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        assert datetime.now(timezone.utc).timestamp()+160<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        for j in pending:assert j['id'].startswith(('61-window-mechanism-','62-finer-full-')),j['id']
        dependencies=[dict(path=str(ROOT/'jobs'/j['id']/'receipt.json')) for j in pending if j['id'].startswith('62-finer-full-')]
        immutable(REG,dict(status='registered',created_utc=now(),experiment_id='UC-B2-chart-supervision-followup-v1',campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],planned_experiment=study.EXPERIMENT,planned_scientific_inputs=inputs,planned_scientific_metadata=metadata,planned_scientific_stages=science.stages(),
            question='Broader supervision atfixedH23small-long architecture,updates,teacher andnormalization. Fixedbothdatasets/fullroster/sourcebounddesign before anynewtargets orfits.',
            dependence='EveryunfinishedH27fullpopulation/bridge/compare stage musthave aterminalreceipt beforeH24cache retirement. This isartifact/resourceclosure, notqualityselection. H26isindependent: reviewedfrozencode usesretainedH20coordinates, H24state/profiles, notH24fullpayload, so itmaycontinueconcurrently.',
            phases='First registeroneverifiedH24full4M cache retirement onlyiffullbounds/floorsfit. Thenafteritscompletedreceipt, register/enqueueall15H25stages onlyifallCPU/GPU/storage/floors/fitcutoff/numericalcutoffchecks pass. No futurecleanupcredit, partialroster orautomaticretry.',
            preservation='Retainexact1Mreferences/allquerymembers; allH24fits/graphs/state/profiles andH27results. H25teacherusesexplicitH20retainedmanifest, oldtargetsH21 andcontrolH23; these remainavailable.',
            scientific_not_yet_admitted=True,preparation_forecast=dict(**f,actual_storage_gib=actual,new_retained_gib_bound=.008,prospective_storage_with_all_reservations_and_closeout_gib=peak),planned_unadmitted_forecast=science.forecast(),stopping='Failedadmission reportsunresolved/reasons; no scientific familyrejection. Changednumericalhypothesis requiresnewidentity. Deadline/capsunchanged.'))
        enqueue(job(RETIRE_JOB,'retire',RETIRE_ADMISSION,paths),dependencies)
    print(json.dumps(dict(status='registered',operation=bind(REG),terminal_dependencies=len(dependencies),preparation_bounds=f,storage_full_bound=peak),indent=2))


def assert_plan(r):
    _,inputs,metadata,_=science.inputs();assert inputs==r['planned_scientific_inputs'] and metadata==r['planned_scientific_metadata'] and science.stages()==r['planned_scientific_stages']


def retire():
    r=registry();assert_plan(r)
    try:cleanup.register()
    except (AssertionError,OSError) as e:
        assert not cleanup.REG.exists(),'Partialretirementregistration requiresreview; enrollmentbarrier preventsexecution.'
        immutable(RETIRE_ADMISSION,dict(status='complete',admitted=False,scientific_status='unresolved',registration=bind(REG),reason=f'{type(e).__name__}: {e}',scope='No retirement orH25numericsadmitted; noautomaticretry.',completed_utc=now()));return
    paths=[b['path'] for b in r['sources']]
    with admission_lock(ROOT):
        enqueue(job(SCIENCE_JOB,'admit_science',SCIENCE_ADMISSION,paths),[dict(path=str(ROOT/'jobs'/cleanup.JOB/'receipt.json')),dict(path=str(cleanup.OUTPUT),status='complete')]);immutable(RETIRE_ADMISSION,dict(status='complete',admitted=True,registration=bind(REG),retirement_registration=bind(cleanup.REG),next_admission_spec=bind(ROOT/'specs'/f'{SCIENCE_JOB}.job.json'),completed_utc=now()))


def admit_science():
    r=registry();assert_plan(r);assert read(cleanup.OUTPUT)['status']=='complete'
    try:science.register()
    except (AssertionError,OSError) as e:
        assert not study.REG.exists(),'Partialscientificregistration requiresreview; enrollmentbarrier preventsexecution.'
        immutable(SCIENCE_ADMISSION,dict(status='complete',admitted=False,scientific_status='unresolved',registration=bind(REG),reason=f'{type(e).__name__}: {e}',forecast=science.forecast(),scope='No H25numericsadmitted. Resource/deadlinelimit isnot scientificrejection; noautomaticretry.',completed_utc=now()));return
    immutable(SCIENCE_ADMISSION,dict(status='complete',admitted=True,registration=bind(REG),scientific_registration=bind(study.REG),enrollment=bind(study.ENROLLED),completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]]()
