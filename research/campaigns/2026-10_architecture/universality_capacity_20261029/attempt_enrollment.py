"""Complete the interrupted enrollment without repeating a numerical stage."""
from .common import *
from .jobs import enqueue
from .scheduler_v3 import admission_lock,alive
from .attempt_allowance import REG as PARENT,FAILED,JOB


def run():
    r=read(PARENT);registration=ROOT/'registrations/operations-coverage-attempt-enrollment-v2.json'
    old=next(v['old'] for v in r['dependency_changes'] if v['old'].startswith('12-project-'))
    retired=ROOT/'retired-queue'/(old+'.json');item=read(retired);original=read(checked(item['spec']))
    assert not (ROOT/'queue'/retired.name).exists() and not (ROOT/'jobs'/old/'receipt.json').exists()
    archive=ROOT/'queue/05-archive-openalex-coverage-finalize-v1.json'
    archive_spec=read(checked(read(archive)['spec']))
    assert archive_spec['argv'][2]==MODULE+'.archive'
    name='12-project-openalex-coverage-finalize-v2'
    deps=[dict(v,path=str(ROOT/'jobs'/JOB/'receipt.json'))
          if v.get('path')==str(ROOT/'jobs'/FAILED/'receipt.json') and v.get('status')=='complete' else v
          for v in item['dependencies']]
    with admission_lock(ROOT):
        state=ROOT/'jobs'/old/'state.json'
        if state.exists():assert not alive(read(state).get('child',{}))
        immutable(registration,dict(status='registered',created_utc=now(),source=bind(__file__),parent=bind(PARENT),
            original=bind(retired),retained_archive_entry=bind(archive),successor=name,
            cause='Enrollment used substring -archive- to classify downstream jobs. The projection identity also contains -archive-order-, so the second immutable specification collided after its old queue entry was retired. Numerical qualification and finalization were already enrolled correctly.',
            change='Enroll the missing projection with an explicit project identity and the successful-finalization dependency. Keep the already correct archive and numerical jobs. Numerical argv, sources, outputs and resource bounds are identical.',
            extra_numerical_work=False))
        successor=dict(original,id=name,registration=bind(registration),
            source_bindings=[*original['source_bindings'],bind(__file__)])
        for k in ('argv','expected_outputs','seconds','threads','memory_gib','disk_gib','gpu'):assert successor[k]==original[k]
        enqueue(successor,deps)
        immutable(ROOT/'reports/coverage-attempt-allowance-admission-v2.json',dict(status='complete',registration=bind(registration),
            original_registration=bind(PARENT),qualification_job='07-attempt-allowance-qualification-v1',
            finalization_job=JOB,archive_job=archive_spec['id'],projection_job=name,forecast=r['forecast'],completed_utc=now()))
    print(name)


if __name__=='__main__':run()
