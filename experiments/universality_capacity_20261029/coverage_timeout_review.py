"""One durable, bounded review of the currently running coverage execution."""
from .common import *
from .jobs import spec, enqueue
from . import resume_fit_v2, retire_rolling_checkpoint
import sys

NAME = 'openalex-coverage1000000-w1024-d2-s42'
OLD = '11-fit-'+NAME
NEW = OLD+'-resume-v2'
REG = ROOT/'registrations/operations-openalex-coverage-timeout-review-v1.json'
OUT = ROOT/'reports/openalex-coverage-timeout-review-v1.json'


def register():
    original = ROOT/'specs'/(OLD+'.job.json')
    inputs = [__file__, resume_fit_v2.__file__, retire_rolling_checkpoint.__file__,
              *[b['path'] for b in read(original)['source_bindings']]]
    inputs = list(dict.fromkeys(inputs))
    immutable(REG, dict(status='registered', experiment_id='UC-B2-coverage-timeout-review-v1',
        created_utc=now(), original_spec=bind(original), sources=[bind(p) for p in inputs],
        purpose='After the current bounded OpenAlex coverage stage closes, verify its terminal evidence and admit at most one exact-state continuation if the already-qualified unchanged conditions pass.',
        rules='No continuation for a complete stage or any failure other than safe timeout124. The existing resume_fit_v2 checks exact full state, scientific identity, exposure, curves and full650874update horizon; requires three recent rates; bounds remaining work by1.25*remaining/median(last3rates)+300seconds, at most8hours, within fit deadline and aggregate budget. A failed check is unresolved and receives no automatic retry.',
        storage='Gate any newly enqueued fit on this completed review receipt. Before releasing it, retain the exact hard-linked safe state and retire only superseded rolling full states under the qualified retention checks. All inference and curve artifacts remain.',
        forecast=dict(review_seconds=180, cpu_core_hours_including_controller_bound=200*2/3600,
                      memory_gib=3, disk_gib=.01, new_gpu_stage_hours=0),
        scope='Operational continuation of the original trajectory, not a second fit, changed scientific hypothesis or numerical restart. Subsequent failure requires fresh review.'))
    job = spec('11b-coverage-timeout-review-openalex', MODULE+'.coverage_timeout_review', ['run'],
               threads=1, memory=3, seconds=180, disk=.01, outputs=[OUT], card='shared',
               experiment='UC-B2-coverage-timeout-review-v1', registration=REG, sources=inputs,
               category='preparation')
    enqueue(job, [dict(path=str(ROOT/'jobs'/OLD/'receipt.json'))])
    print(str(REG))


def run():
    r = read(REG)
    for b in r['sources']:
        checked(b)
    receipt_path = ROOT/'jobs'/OLD/'receipt.json'
    receipt = read(receipt_path)
    assert not OUT.exists()
    if receipt['status'] == 'complete':
        immutable(OUT, dict(status='complete', disposition='continuation_not_needed',
            registration=bind(REG), original_receipt=bind(receipt_path), completed_utc=now()))
        return
    if receipt.get('returncode') != 124:
        immutable(OUT, dict(status='complete', disposition='not_eligible_for_automatic_continuation',
            registration=bind(REG), original_receipt=bind(receipt_path), completed_utc=now(),
            conclusion='Scientific comparison unresolved; inspect the failure before any new execution.'))
        return
    original_enqueue = resume_fit_v2.enqueue
    def gated(value, dependencies=()):
        if value['id'] == NEW:
            dependencies = [*dependencies, dict(path=str(OUT), status='complete')]
        return original_enqueue(value, dependencies)
    resume_fit_v2.enqueue = gated
    try:
        try:
            resume_fit_v2.register(OLD)
        except AssertionError as error:
            # The qualified registrar checks all admission gates before creating
            # its scientific continuation registration. Never silently accept a
            # partial enrollment or retry it.
            assert not (ROOT/'registrations'/(NAME+'-safe-resume-v2.json')).exists()
            immutable(OUT, dict(status='complete', disposition='review_required', reason=str(error),
                registration=bind(REG), original_receipt=bind(receipt_path), completed_utc=now(),
                conclusion='No continuation admitted. Remaining comparison unresolved, not a negative finding.'))
            return
    finally:
        resume_fit_v2.enqueue = original_enqueue
    retire_rolling_checkpoint.run(NAME)
    immutable(OUT, dict(status='complete', disposition='one_exact_state_continuation_registered',
        registration=bind(REG), original_receipt=bind(receipt_path), successor=NEW,
        continuation=bind(ROOT/'registrations'/(NAME+'-safe-resume-v2.json')),
        retention=bind(ROOT/'audits'/(NAME+'-rolling-state-retirement-v1.json')),
        completed_utc=now()))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
