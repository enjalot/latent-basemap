"""Prioritize public truth for the first completed new 4M fit.

Only queue order and successor identifiers change. The numerical producer,
resource bounds, reference panels and independent review remain unchanged.
"""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import sys

ADMISSION = ROOT / 'registrations/first-completed-public-truth-priority-v1.json'


def stage():
    prior = ROOT / 'registrations/public-truth-memory-admission-v2.json'
    admitted = read(prior)
    old = 'bench4m-jina-fineweb-en-truth-dev_queries-memory-v2'
    new = old + '-priority-v3'
    old_review = 'bench4m-jina-fineweb-en-truth-dev_queries-review-memory-v2'
    new_review = old_review + '-priority-v3'
    spec_path = ROOT / 'specs' / (old + '.job.json')
    spec = read(spec_path)
    queue = read(ROOT / 'queue' / (old + '.json'))
    record = next(x for x in admitted['jobs'] if x['job'] == bind(spec_path))
    assert admitted['status'] == 'admitted' and not admitted['failures']
    assert record['dataset'] == 'jina-fineweb-en' and record['query_role'] == 'dev_queries'
    for identifier in (old, old_review):
        assert not (ROOT / 'jobs' / identifier / 'state.json').exists()
    fit = ROOT / 'benchmarks/jina-fineweb-en/4m/U2-d/receipt.json'
    assert fit.exists()
    immutable(ROOT / 'queue-cancelled' / (old + '.json'), dict(
        reason='Evaluate the first completed new canonical 4M fit before long neural fits.',
        successor=new, cancelled_utc=now()))
    job(new, spec['argv'], gpu=spec['gpu'], fit=spec['is_fit'],
        seconds=spec['seconds'], threads=spec['threads'], memory=spec['memory_gib'],
        disk=spec['disk_gib'], outputs=spec['expected_outputs'], env=spec['env'],
        dependencies=[*queue['dependencies'], ADMISSION], priority=54)
    successor_path = ROOT / 'specs' / (new + '.job.json')
    successor = read(successor_path)
    assert {k: v for k, v in successor.items() if k != 'id'} == {
        k: v for k, v in spec.items() if k != 'id'}
    rq = read(ROOT / 'queue' / (old_review + '.json'))
    rs = read(rq['job']['path'])
    immutable(ROOT / 'queue-cancelled' / (old_review + '.json'), dict(
        reason='Bind the unchanged independent public-truth reviewer to the priority successor.',
        successor=new_review, cancelled_utc=now()))
    job(new_review, [PYTHON, '-m', MODULE + '.first_completed_truth_priority', 'review', new],
        seconds=rs['seconds'], threads=rs['threads'], memory=rs['memory_gib'],
        disk=rs['disk_gib'], outputs=rs['expected_outputs'],
        dependencies=[ADMISSION, ROOT / 'jobs' / new / 'receipt.json', *spec['expected_outputs']],
        priority=rq['priority'])
    for identifier in (new, new_review):
        validate(read(ROOT / 'specs' / (identifier + '.job.json')), read(ROOT / 'campaign.json'))
    immutable(ADMISSION, dict(status='admitted', failures=[], predecessor=bind(prior),
        jobs=[dict(record, job=bind(successor_path))], original_job=bind(spec_path),
        completed_fit=bind(fit), original_priority=queue['priority'], priority=54,
        numerical_arguments_and_resource_bounds_identical=True,
        other_truth_jobs_unchanged=True, source=bind(Path(__file__)), admitted_utc=now()))
    print('One public Fineweb development-truth job prioritized at54; exact producer and review unchanged.')


def review(identifier):
    from experiments.benchmark_20261019.review_public_truth_execution_v4 import review as audit
    spec = ROOT / 'specs' / (identifier + '.job.json')
    entry = next(x for x in read(ADMISSION)['jobs'] if x['job'] == bind(spec))
    assert entry['dataset'] == 'jina-fineweb-en' and entry['query_role'] == 'dev_queries'
    directory = ROOT / 'reports/truth-reviews/jina-fineweb-en'
    request = directory / 'dev_queries.priority-v3.request.json'
    truth = ROOT / 'truth/jina-fineweb-en/dev_queries/jina-fineweb-en/density_truth_receipt.json'
    immutable(request, dict(jobs=[dict(admission=bind(ADMISSION), job_spec=bind(spec),
        job_receipt=bind(ROOT / 'jobs' / identifier / 'receipt.json'), truth_receipt=bind(truth))]))
    audit(ROOT, request, directory / 'dev_queries.json')


if __name__ == '__main__':
    {'stage': stage, 'review': review}[sys.argv[1]](*sys.argv[2:])
