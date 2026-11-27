"""Finish a partial control-plane enrollment without restarting numerical work."""
from .common import *
from .jobs import enqueue
from .scheduler_v3 import admission_lock, alive
from . import retire_rolling_checkpoint
import resource

NAME = 'openalex-coverage1000000-w1024-d2-s42'
ORIGINAL = '11-fit-'+NAME
PENDING = ORIGINAL+'-resume-v2'
NEW = PENDING+'-enrollment-v2'
REG = ROOT/'registrations/operations-openalex-coverage-enrollment-repair-v2.json'
OUT = ROOT/'reports/openalex-coverage-timeout-review-v2.json'


def inactive(name):
    assert not (ROOT/'jobs'/name/'receipt.json').exists()
    p = ROOT/'jobs'/name/'state.json'
    if p.exists():
        s = read(p)
        assert not (s.get('status') == 'running' and
                    (alive(s.get('controller', {})) or alive(s.get('child', {}))))


def run():
    started = resource.getrusage(resource.RUSAGE_SELF)
    resume_path = ROOT/'registrations'/(NAME+'-safe-resume-v2.json')
    resume = read(resume_path)
    for b in resume['sources']:
        checked(b)
    original = read(checked(resume['original_job']))
    assert original['status'] == 'failed' and original['returncode'] == 124
    review_path = ROOT/'jobs/11b-coverage-timeout-review-openalex/receipt.json'
    assert read(review_path)['status'] == 'failed'
    assert not (ROOT/'reports/openalex-coverage-timeout-review-v1.json').exists()
    with admission_lock(ROOT):
        inactive(PENDING)
        item = read(ROOT/'queue'/(PENDING+'.json')); pending = read(checked(item['spec']))
        assert pending['argv'] == [PYTHON,'-m',MODULE+'.resume_fit_v2','run',str(resume_path)]
        assert pending['seconds'] == resume['forecast']['seconds'] == 3024
        immutable(REG, dict(status='registered', experiment_id='UC-B2-coverage-enrollment-repair-v2',
            created_utc=now(), source=bind(__file__), continuation=bind(resume_path),
            predecessor_spec=item['spec'], failed_review=bind(review_path),
            cause='The original registrar treated every dependency on the failed fit receipt as a successful-fit consumer. The live timeout-review job itself depended on that receipt, so its own live-process guard correctly stopped enrollment after creating the continuation registration and gated fit spec.',
            repair='Keep the verified289238-update continuation state and unchanged3024second forecast. Retire only the unexecuted gated fit spec, then rewire only projection/archive consumers explicitly requiring the original fit status complete. Do not rewire or rerun the terminal failed review. Release the successor only after the superseded rolling state is verified/retired and this review completes.',
            scientific_change='None. Same full650874update horizon, exact-state adapter, inputs, optimizer/RNG/sampler/exposure/curves, numerical sources and gates. No second continuation or numerical restart.',
            retention_source=bind(retire_rolling_checkpoint.__file__)))
        os.replace(ROOT/'queue'/(PENDING+'.json'),ROOT/'retired-queue'/(PENDING+'.json'))
        successor = dict(pending,id=NEW,registration=bind(REG),
                         experiment_id='UC-B2-coverage-enrollment-repair-v2',
                         source_bindings=[*pending['source_bindings'],bind(__file__)])
        enqueue(successor,[dict(path=str(OUT),status='complete')])
        replaced = []
        for p in sorted((ROOT/'queue').glob('*.json')):
            record = read(p)
            predicate = lambda d: d.get('path') == str(ROOT/'jobs'/ORIGINAL/'receipt.json') and d.get('status') == 'complete'
            if not any(predicate(d) for d in record['dependencies']):
                continue
            child = read(checked(record['spec'])); inactive(child['id'])
            os.replace(p,ROOT/'retired-queue'/p.name)
            new_child = dict(child,id=child['id']+'-resume-enrollment-v2')
            deps = [dict(d,path=str(ROOT/'jobs'/NEW/'receipt.json')) if predicate(d) else d for d in record['dependencies']]
            enqueue(new_child,deps); replaced.append(dict(old=child['id'],new=new_child['id']))
    retire_rolling_checkpoint.run(NAME)
    for b in resume['preexisting_scientific_exports']:
        checked(b)
    immutable(OUT,dict(status='complete',disposition='partial_enrollment_repaired_without_numerical_restart',
        registration=bind(REG),continuation=bind(resume_path),successor=NEW,
        original_failed_fit=resume['original_job'],failed_review=bind(review_path),
        dependencies_replaced=replaced,
        retention=bind(ROOT/'audits'/(NAME+'-rolling-state-retirement-v1.json')),
        completed_utc=now()))
    ended = resource.getrusage(resource.RUSAGE_SELF)
    write(ROOT/'accounting/coverage-enrollment-repair-v2.json',dict(id='coverage-enrollment-repair-v2',
        card='shared',category='preparation',cpu_seconds=ended.ru_utime+ended.ru_stime-started.ru_utime-started.ru_stime+2,
        gpu_stage_seconds=0,updated_utc=now(),basis='Measured manual review/retention work plus2CPU-second startup margin; retention helper separately records a conservative overlapping small charge.'))
    print(json.dumps(dict(status='complete',successor=NEW,dependencies_replaced=replaced),indent=2))


if __name__ == '__main__':
    run()
