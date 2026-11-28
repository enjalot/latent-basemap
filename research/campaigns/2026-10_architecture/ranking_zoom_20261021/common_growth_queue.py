"""Run the frozen growth/stability diagnostic on the corrected 2D models."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from .bootstrap import ROOT, REPO, sha, write


BASE = 'oa-2000000-N2-common-v3'
LARGE = 'oa-4000000-N2-common-v3'
REGISTRATION = ROOT/'reports/common-growth-stability-registration-v1.json'


def bind(path):
    return dict(path=str(path), sha256=sha(path))


def read(path):
    return json.loads(Path(path).read_text())


def run():
    registration = read(REGISTRATION)
    for item in registration['frozen_sources']:
        assert bind(item['path']) == item
    assert bind(registration['template']['path']) == registration['template']
    assert bind(registration['baseline_fit']['path']) == registration['baseline_fit']
    assert bind(registration['qualification']['path']) == registration['qualification']
    assert read(registration['qualification']['path'])['status'] == 'passed'
    assert bind(ROOT/'specs'/f'{LARGE}.json') == registration['expected_4m_fit_spec']
    spec = read(registration['template']['path'])
    fits = []
    for size, key in [(2000000, BASE), (4000000, LARGE)]:
        fit_path = ROOT/'correction'/key/'fit_receipt.json'
        review_path = ROOT/'reports'/f'{key}-review.json'
        fit, review = read(fit_path), read(review_path)
        assert fit['status'] == 'complete' and review['status'] == 'passed'
        assert review['fit_receipt'] == bind(fit_path) and review['test_queries_opened'] is False
        assert fit['binding']['train_rows'] == size and fit['binding']['dimension'] == 2
        assert fit['binding']['recipe']['seed'] == 42
        assert fit['realized_positive_lr_updates'] == fit['target_updates'] == {2000000:323102, 4000000:650874}[size]
        spec['fits'][str(size)] = dict(fit_receipt=bind(fit_path), fit_review=bind(review_path))
        fits.append(fit)
    for field in ('core_source_sha256', 'runner_source_sha256', 'umap_vendor_site_sha256',
                  'role_manifest_sha256', 'input_dim'):
        assert fits[0]['binding'][field] == fits[1]['binding'][field]
    assert fits[0]['binding']['recipe']['recipe_id'] == fits[1]['binding']['recipe']['recipe_id']
    constructors = [{k:v for k,v in f['binding']['constructor'].items()
                     if k not in ('n_epochs', 'total_steps_estimate', 'rankneg_window')} for f in fits]
    assert constructors[0] == constructors[1]
    input_path = ROOT/'specs/openalex-common-2m-to-4m-growth-v1.json'
    assert not input_path.exists(); write(input_path, spec)
    output = ROOT/'reports/openalex-common-2m-to-4m-growth-v1.json'
    review_output = ROOT/'reports/openalex-common-2m-to-4m-growth-review-v1.json'
    from .correction_scores import run_job
    stages = [
        ('oa-common-2m-to-4m-growth-v1', 'experiments.benchmark_20261019.growth_stability_adapter_v2',
         ['--spec', str(input_path), '--out', str(output)], output),
        ('oa-common-2m-to-4m-growth-review-v1', 'experiments.ranking_zoom_20261021.review_growth_stability',
         ['--spec', str(input_path), '--job', str(ROOT/'jobs/oa-common-2m-to-4m-growth-v1/receipt.json'),
          '--output', str(output), '--result', str(review_output)], review_output)]
    receipts = []
    for key, module, args, expected in stages:
        job_path = ROOT/'specs'/f'{key}.job.json'; assert not job_path.exists()
        write(job_path, dict(id=key, threads=2, memory_gib=2, seconds=180, gpu=False, disk_gib=.01,
            argv=[str(REPO/'.venv/bin/python'), '-m', module, *args], expected_outputs=[str(expected)]))
        assert run_job(str(job_path))['returncode'] == 0
        receipts.append(bind(ROOT/'jobs'/key/'receipt.json'))
    assert read(output)['status'] == 'complete' and read(review_output)['status'] == 'passed'
    assert read(review_output)['output'] == bind(output)
    for item in registration['frozen_sources']:
        assert bind(item['path']) == item
    jobs = [read(item['path']) for item in receipts]
    elapsed = (datetime.fromisoformat(jobs[-1]['ended_utc'])-datetime.fromisoformat(jobs[0]['started_utc'])).total_seconds()
    closure = ROOT/'reports/common-growth-stability-complete-v1.json'
    assert not closure.exists()
    write(closure, dict(status='complete', registration=bind(REGISTRATION), input_spec=bind(input_path),
        output=bind(output), review=bind(review_output), jobs=receipts, elapsed_seconds=elapsed,
        cpu_worker_seconds=sum(j['cpu_seconds'] for j in jobs), gpu_job_seconds=0,
        scope='Frozen benchmark stability diagnostic on corrected common-recipe 2M/4M coordinates; no new fit or threshold.',
        sealed_test_opened=False))
    return closure


def main():
    progress = ROOT/'common-growth-progress.json'
    deadline = datetime.fromisoformat(read(ROOT/'campaign.json')['deadline_utc'])
    fit_review = ROOT/'reports'/f'{LARGE}-review.json'
    try:
        while not fit_review.exists():
            assert datetime.now(timezone.utc) < deadline
            write(progress, dict(status='waiting_for_4m_fit_review'))
            time.sleep(20)
        assert read(fit_review)['status'] == 'passed'
        write(progress, dict(status='scoring_and_reviewing'))
        closure = run()
        write(progress, dict(status='complete', output=bind(closure)))
    except BaseException as exc:
        write(ROOT/'common-growth-error.json',
              dict(error=repr(exc), utc=datetime.now(timezone.utc).isoformat()))
        raise


if __name__ == '__main__':
    main()
