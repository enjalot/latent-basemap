"""One-shot durable H37 admission after actual H36 resource closure."""
from .common import *
from . import chart_resolution_depth_register as science
from . import chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec, enqueue
import sys

REG=ROOT/'registrations/operations-chart-resolution-depth-admission-v1.json'
OUT=ROOT/'audits/chart-resolution-depth-admission-v1.json'
ENROLLED=ROOT/'audits/chart-resolution-depth-admission-enrolled-v1.json'
JOB='07-chart-resolution-depth-admission-v1'


def register():
    assert not REG.exists() and not science.study.REG.exists()
    _,_,paths=science.draft();paths=list(dict.fromkeys([__file__,*paths]))
    review=ROOT/'audits/chart-resolution-depth-prospective-review-v1.json';assert read(review)['status']=='passed'
    dependencies=[ROOT/'jobs'/('74-full-window-lookup-01-run-'+ds)/'receipt.json' for ds in ('openalex','monet')]
    dependencies.append(ROOT/'jobs/04-retire-closed-student-state-v1/receipt.json')
    stage=dict(id=JOB,action='admit',seconds=180,threads=1,memory=4,disk=.004,gpu=False,fit=False)
    with admission_lock(ROOT):
        f=budgets.forecast([stage]);assert not budgets.failures(f),budgets.failures(f)
        immutable(REG,dict(status='registered',experiment_id='UC-B2-chart-resolution-depth-admission-v1',created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],review=bind(review),
            retirement=bind(ROOT/'retentions/closed-student-state-v1/complete.json'),
            dependencies=list(map(str,dependencies)),prospective_scientific_roster=science.stages(),
            proposed_scientific_forecast=science.forecast(),operation_forecast=f,
            purpose='After actual terminal H36 receipts, reforecast the already reviewed H37 roster and enroll it only if all original caps, floors, fit/numerical cutoffs and extra materialization allowance pass. This operation has no GPU authority by itself.',
            independence='H36 receipt status only releases resources; its quality or serving outcome is not a scientific gate for H37. Retired old student execution/cache artifacts are not restored. Models and existing training labels are exact retained inputs.',
            stopping='One180sCPU1 operation. If any current bound fails, preserve a resource-limited admission result without enrolling any scientific stage; no polling or automatic retry. Any later changed scope needs a new identity. No ceiling or deadline amendment.'))
        j=spec(JOB,MODULE+'.chart_resolution_depth_admission',['run'],threads=1,memory=4,seconds=180,disk=.004,outputs=[OUT],
            card='shared',experiment='UC-B2-chart-resolution-depth-admission-v1',registration=REG,sources=paths,category='preparation')
        enqueue(j,[dict(path=str(ENROLLED),status='complete'),*[dict(path=str(p)) for p in dependencies]])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),created_utc=now()))
    print(json.dumps(dict(registration=bind(REG),dependencies=list(map(str,dependencies)),operation_forecast=f),indent=2))


def run():
    r=read(REG)
    for b in r['sources']:checked(b)
    checked(r['review']);checked(r['retirement'])
    for p in r['dependencies']:assert read(p)['status'] in ('complete','failed')
    assert science.stages()==r['prospective_scientific_roster'] and not science.study.REG.exists()
    f=science.forecast();failures=budgets.failures(f)
    if f['prospective_storage_plus_one_largest_materializing_stage_gib']>=6:failures.append('additional_materializing_stage')
    if failures:
        immutable(OUT,dict(status='complete',scientific_status='unresolved',registration=bind(REG),forecast=f,reason=failures,
            no_scientific_stage_enrolled=True,completed_utc=now()));return
    science.register()
    assert read(science.study.ENROLLED)['status']=='complete'
    immutable(OUT,dict(status='complete',scientific_status='admitted',registration=bind(REG),
        scientific_registration=bind(science.study.REG),enrollment=bind(science.study.ENROLLED),forecast=f,completed_utc=now()))


if __name__=='__main__':
    globals()[sys.argv[1]]()
