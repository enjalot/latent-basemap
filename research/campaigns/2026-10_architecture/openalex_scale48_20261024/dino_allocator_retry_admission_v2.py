"""Preserve the pre-existing forecast barrier when admitting the DINO retry."""
from .common import *
from . import dino_allocator_retry as old
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import sys

QUAL=ROOT/'reports/dino-full-allocator-admission-qualification-v2.json'
REG=ROOT/'registrations/dino-full-allocator-admission-v2.json'
CURRENT=old.OLD+'-review-after-forecast-v3'


def qualify():
    q=read(old.QUAL);assert q['status']=='passed' and q['source']==bind(old.__file__)
    previous=read(old.REG);assert previous['qualification']==bind(old.QUAL)
    cancellation=ROOT/'queue-cancelled'/(old.OLD+'-review.json')
    assert read(cancellation)['successor']==CURRENT
    rq=read(ROOT/'queue'/(CURRENT+'.json'));review=read(rq['job']['path'])
    assert rq['job']==bind(rq['job']['path'])
    forecast=ROOT/'reports/benchmark-scaling-forecasts/monet-dino-full-N2.json'
    assert str(forecast) in rq['dependencies']
    assert not (ROOT/'queue-cancelled'/(CURRENT+'.json')).exists()
    assert read(ROOT/'jobs'/CURRENT/'state.json')['status']=='failed'
    assert read(ROOT/'jobs'/CURRENT/'receipt.json')['status']=='failed'
    assert not (ROOT/'benchmarks/monet-dino-full/4m/N2/review.json').exists()
    assert not (ROOT/'specs'/(old.NEW+'.job.json')).exists()
    old_receipt=str(ROOT/'jobs'/old.OLD/'receipt.json');new_receipt=str(ROOT/'jobs'/old.NEW/'receipt.json')
    argv=review['argv'].copy();assert argv[argv.index('--job')+1]==old_receipt
    argv[argv.index('--job')+1]=new_receipt
    candidate=dict(review,id=old.NEW+'-review',argv=argv)
    validate_job(candidate,read(ROOT/'campaign.json'))
    deps=[new_receipt if p==old_receipt else p for p in rq['dependencies']]
    deps.append(str(Path(q['revised_fit_spec']['output_dir'])/'complete.json'))
    assert str(forecast) in deps and old_receipt not in deps
    assert {k for k in review if review[k]!=candidate[k]}=={'id','argv'}
    assert sum(a!=b for a,b in zip(review['argv'],candidate['argv']))==1
    immutable(QUAL,dict(status='passed',source=bind(__file__),prior_source=bind(old.__file__),
        resource_qualification=bind(old.QUAL),partial_admission=bind(old.REG),
        original_review_cancellation=bind(cancellation),current_review_queue=bind(ROOT/'queue'/(CURRENT+'.json')),
        current_review_spec=rq['job'],failed_review_execution=bind(ROOT/'jobs'/CURRENT/'receipt.json'),
        revised_review_spec=candidate,revised_review_dependencies=deps,
        unchanged_forecast_barrier=str(forecast),no_jobs_were_written_by_failed_v1_admission=True,
        preserved_failed_receipt=previous['preserved_failed_fit'],completed_utc=now()))
    print('DINO retry admission qualified with the original forecast dependency.',flush=True)


def admit():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(__file__)
    for key in ['prior_source','resource_qualification','partial_admission','original_review_cancellation','current_review_queue','current_review_spec','preserved_failed_receipt','failed_review_execution']:
        assert bind(q[key]['path'])==q[key]
    resource=read(old.QUAL);out=Path(resource['revised_fit_spec']['output_dir'])
    assert read(ROOT/'jobs'/CURRENT/'state.json')['status']=='failed' and not (ROOT/'jobs'/old.NEW/'state.json').exists()
    failed=out/'fit_receipt.json'
    assert sha(failed)==q['preserved_failed_receipt']['sha256']
    immutable(REG,dict(status='admitted',source=bind(__file__),qualification=bind(QUAL),resource_qualification=bind(old.QUAL),
        previous_partial_admission=bind(old.REG),failed_attempt=resource['failed_execution'],
        preserved_failed_fit=q['preserved_failed_receipt'],failed_review_execution=q['failed_review_execution'],
        failed_receipt_relocated_from=str(failed),
        numerical_job_spec_unchanged_from_resource_qualification=True,
        forecast_dependency_retained=q['unchanged_forecast_barrier'],registered_utc=now()))
    immutable(ROOT/'queue-cancelled'/(CURRENT+'.json'),dict(reason='Bind the canonical full-dose review to the resource-only restart and retain the historical forecast barrier.',successor=old.NEW+'-review',registration=bind(REG)))
    s=resource['revised_job_spec'];oldq=read(ROOT/'queue'/(old.OLD+'.json'))
    job(old.NEW,s['argv'],gpu=True,fit=True,seconds=s['seconds'],threads=s['threads'],memory=s['memory_gib'],disk=s['disk_gib'],
        outputs=s['expected_outputs'],dependencies=[*oldq['dependencies'],old.READY,old.REG,old.QUAL,REG,QUAL],priority=oldq['priority'],env=s['env'])
    assert read(ROOT/'specs'/(old.NEW+'.job.json'))==s
    s=q['revised_review_spec'];rq=read(q['current_review_queue']['path'])
    job(s['id'],s['argv'],seconds=s['seconds'],threads=s['threads'],memory=s['memory_gib'],disk=s['disk_gib'],
        outputs=s['expected_outputs'],dependencies=q['revised_review_dependencies'],priority=rq['priority'])
    assert read(ROOT/'specs'/(s['id']+'.job.json'))==s
    # The preserved failed attempt has its own path; the canonical output path
    # belongs to the new producer and must not masquerade as its completed fit.
    assert sha(failed)==sha(q['preserved_failed_receipt']['path'])
    failed.unlink()
    print('DINO restart and forecast-gated review queued; original failed execution and fit receipt retained.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
