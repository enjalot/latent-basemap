"""Supplementary continuity measurements for all four registered annealing checkpoints."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import signal
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import ROOT, disk_guard, sha256, write_json
from continuity_validation import continuity, exhaustive_witnesses
from campaign_dose_cohorts import inputs, cohort_summary

CAMPAIGN = ROOT / 'research/fidelity-20261017'
STUDY = CAMPAIGN / 'anneal-continuity-v1'


def read(path):
    return json.loads(path.read_text())


def guard(stage, active_seconds, **detail):
    disk_guard(ROOT, .05 * 2**30)
    available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                         if x.startswith('MemAvailable:'))) * 1024
    if available < 16 * 2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 4 * 2**30:
        raise MemoryError('CPU resource limit')
    if active_seconds > 600 or time.time() >= datetime(2026, 10, 18, 0, 25, 27, tzinfo=timezone.utc).timestamp():
        raise TimeoutError('Active CPU cap or campaign deadline')
    write_json(STUDY / 'progress.json', {'status': stage, 'pid': os.getpid(),
        'updated_utc': datetime.now(timezone.utc).isoformat(), 'active_seconds': active_seconds, **detail})


def analyze(dimension, updates, truth, labels, plan):
    started = time.monotonic()
    folder = CAMPAIGN / f'anneal/cosine-{dimension}d/u{updates:07d}'
    score, fit = read(folder / 'score.json'), read(folder / 'complete.json')
    if (fit['status'] != 'complete' or fit['dimension'] != dimension or fit['completed_total'] != updates
        or fit['campaign_contract_sha256'] != plan['anneal_contract_sha256']
        or fit['worker_sha256'] != plan['anneal_worker_sha256'] or fit['final_test_queries_used']):
        raise ValueError('Unqualified annealing checkpoint')
    if (score['status'] != 'complete' or score['final_test_queries_used']
        or score['truth_sha256'] != plan['truth_receipt_sha256']
        or score['binding']['fit_receipt_sha256'] != sha256(folder / 'complete.json')):
        raise ValueError('Unqualified annealing score')
    if sha256(folder / 'evaluation.f32.npy') != fit['files']['evaluation.f32.npy']:
        raise ValueError('Changed annealing map')
    points = np.load(folder / 'evaluation.f32.npy')
    if points.shape != (255000, dimension):
        raise ValueError('Changed query/reference panel')
    values, diagnostic = continuity(points[:250000], points[250000:], *truth)
    witnesses = exhaustive_witnesses(points[:250000], points[250000:], *truth, values)
    groups, macros = cohort_summary(values[:, None], labels)
    base = CAMPAIGN / f'dose-cohorts-v1/{dimension}d/u{updates:07d}'
    receipt = read(base / 'complete.json')
    if receipt['status'] != 'complete' or receipt['contract_sha256'] != plan['dose_cohorts_contract_sha256']:
        raise ValueError('Unqualified constant continuity')
    if sha256(base / 'continuity.f64.npy') != receipt['continuity_sha256']:
        raise ValueError('Changed constant continuity')
    control = np.load(base / 'continuity.f64.npy')
    if control.shape != values.shape or receipt['exhaustive_witnesses']['status'] != 'passed':
        raise ValueError('Invalid constant continuity scope')
    np.testing.assert_allclose(control.mean(), receipt['global_means'][-1], atol=1e-14, rtol=0)
    output = STUDY / f'{dimension}d-u{updates:07d}'
    output.mkdir(exist_ok=False)
    np.save(output / 'continuity.f64.npy', values)
    record = {'status': 'complete', 'dimension': dimension, 'total_updates': updates,
        'constant_mean': float(control.mean()), 'cosine_mean': float(values.mean()),
        'mean_difference': float((values-control).mean()),
        'cosine_cohorts': groups, 'cosine_cohort_macro': {k:v[0] for k,v in macros.items()},
        'macro_differences': {field: macros[field][0]-receipt['cohort_macro'][field][-1] for field in macros},
        'continuity_diagnostic': diagnostic, 'exhaustive_witnesses': witnesses,
        'anneal_fit_receipt_sha256': sha256(folder / 'complete.json'),
        'anneal_score_receipt_sha256': sha256(folder / 'score.json'),
        'constant_receipt_sha256': sha256(base / 'complete.json'),
        'constant_continuity_sha256': receipt['continuity_sha256'],
        'continuity_sha256': sha256(output / 'continuity.f64.npy'),
        'study_contract_sha256': sha256(STUDY / 'contract.json'),
        'seconds': time.monotonic()-started, 'final_test_queries_used': False}
    write_json(output / 'complete.json', record)
    return record, values-control


def summarize(records, differences, terminal, active_seconds):
    keys = sorted(records)
    delta = np.stack([differences[k] for k in keys], axis=1)
    rng = np.random.default_rng(2026101721)
    boot = np.empty((10000, len(keys)))
    for begin in range(0, len(boot), 100):
        draw = rng.integers(0, 5000, size=(100, 5000))
        boot[begin:begin+100] = delta[draw].mean(axis=1)
    ci = np.quantile(boot, [.025/4, 1-.025/4], axis=0)
    contrasts = []
    for i,key in enumerate(keys):
        record = records[key]
        contrasts.append({name: record[name] for name in ['dimension','total_updates','constant_mean',
            'cosine_mean','mean_difference','macro_differences','seconds']})
        contrasts[-1]['family95_interval'] = ci[:,i].tolist()
    write_json(STUDY / 'summary.json', {'status': 'complete' if terminal else 'interim',
        'updated_utc': datetime.now(timezone.utc).isoformat(), 'contrasts': contrasts,
        'registered_family_size': 4, 'contract_sha256': sha256(STUDY / 'contract.json'),
        'completed_receipts': {k:sha256(STUDY / k / 'complete.json') for k in keys},
        'active_seconds_before_summary': active_seconds,
        'uncertainty': '10K paired query bootstrap; family4 even for interim results; seed2026101721; fitted-model conditional evidence',
        'interpretation': 'Supplementary development diagnostic after recall inspection; original annealing gates unchanged',
        'final_test_queries_used': False, 'gpu_used': False})


def run():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only environment required')
    started = time.monotonic()
    plan = read(STUDY / 'contract.json')
    execution = read(STUDY / 'execution.json')
    if sha256(Path(__file__).with_name('manifest.json')) != execution['manifest_sha256']:
        raise ValueError('Changed execution manifest')
    for name,digest in read(Path(__file__).with_name('manifest.json')).items():
        if sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError('Changed frozen helper: '+name)
    for path,digest in plan['input_sha256'].items():
        if sha256(Path(path)) != digest:
            raise ValueError('Changed bound input: '+path)
    truth, labels = inputs(read(CAMPAIGN / 'dose-cohorts-v1/contract.json'))
    active = time.monotonic()-started
    records, differences = {}, {}
    while len(records) < 4:
        changed = False
        for dimension in [2, 3]:
            for updates in [150000, 200000]:
                key = f'{dimension}d-u{updates:07d}'
                if key in records or not (CAMPAIGN / f'anneal/cosine-{dimension}d/u{updates:07d}/score.json').exists():
                    continue
                guard('measuring', active, endpoint=key)
                t = time.monotonic()
                records[key], differences[key] = analyze(dimension, updates, truth, labels, plan)
                active += time.monotonic()-t
                changed = True
        if changed:
            t = time.monotonic()
            summarize(records, differences, len(records)==4, active)
            active += time.monotonic()-t
        stored = sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file())
        if stored > .05 * 2**30:
            raise RuntimeError('Storage cap')
        guard('complete' if len(records)==4 else 'waiting_for_checkpoint', active, complete=len(records))
        if len(records)<4:
            time.sleep(5)


if __name__ == '__main__':
    def interrupted(*unused):
        raise InterruptedError('Supplementary measurement interrupted')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        with threadpool_limits(limits=4):
            run()
    except Exception as exc:
        write_json(STUDY / 'error.json', {'status': 'failed', 'error': repr(exc),
                   'updated_utc': datetime.now(timezone.utc).isoformat()})
        raise
