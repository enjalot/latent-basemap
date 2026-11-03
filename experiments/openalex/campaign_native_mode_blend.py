"""Bounded CPU study of partial movement toward fixed native-anchor placement."""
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
from campaign_density_score import truth_arrays, exhaustive_witnesses
from continuity_validation import continuity, exhaustive_witnesses as continuity_witnesses
from score_validation import map_recall


C = ROOT / 'research/fidelity-20261017'
STUDY = C / 'native-mode-blend-v1'
BUDGETS = {'original250k': [15, 30, 50, 100, 250, 500, 1000, 2000],
           'density2m': [15, 250, 2000, 16000]}


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def guard(stage, started, **details):
    disk_guard(ROOT, .25 * 2**30)
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    if available < 16 * 2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 4 * 2**30:
        raise MemoryError('Host resource limit')
    elapsed = time.monotonic() - started
    if elapsed > 600 or time.time() >= datetime(2026, 10, 18, 0, 25, 27, tzinfo=timezone.utc).timestamp():
        raise TimeoutError('CPU cap or campaign deadline')
    write_json(STUDY / 'progress.json', {'status': stage, 'pid': os.getpid(),
               'updated_utc': now(), 'seconds': elapsed, **details})


def macros(values, metadata):
    result = {}
    for field in ['field', 'decade', 'type']:
        labels = np.array([row[field] or 'unknown' for row in metadata])
        means = [values[labels == value].mean(axis=0) for value in np.unique(labels)
                 if np.count_nonzero(labels == value) >= 20]
        result[field] = np.mean(means, axis=0).tolist()
    return result


def qualify():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only environment required')
    plan, execution = read(STUDY / 'contract.json'), read(STUDY / 'execution.json')
    if execution['contract_sha256'] != sha256(STUDY / 'contract.json'):
        raise ValueError('Changed study contract')
    manifest_path = Path(__file__).with_name('manifest.json')
    if sha256(manifest_path) != execution['manifest_sha256']:
        raise ValueError('Changed code manifest')
    for name, digest in read(manifest_path).items():
        if sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError('Changed frozen helper: ' + name)
    for name, digest in plan['input_sha256'].items():
        if sha256(Path(name)) != digest:
            raise ValueError('Changed input: ' + name)
    if plan['alphas'] != [.25, .5, .75] or plan['bootstrap_family_size'] != 48:
        raise ValueError('Unexpected experiment family')
    metadata = read(ROOT / 'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata],
                                 np.load(C / 'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT / 'validation/source-truth'),
              'density2m': truth_arrays(C / 'density-2m-v1/source-truth', nested=True)}
    return plan, metadata, truths


def run():
    started = time.monotonic()
    guard('qualifying', started)
    plan, metadata, truths = qualify()
    contrasts, differences, candidates = [], [], []
    for dimension in [2, 3]:
        direct_folder = C / f'density-300k-v1/maps/2m-constant-{dimension}d-300000'
        placed_folder = C / f'native-anchor-placement-2m-v1/{dimension}d'
        direct = np.load(direct_folder / 'coordinates.f32.npy', mmap_mode='r')
        placed = np.load(placed_folder / 'coordinates.f32.npy', mmap_mode='r')
        if direct.shape != placed.shape or direct.shape != (2005000, dimension):
            raise ValueError('Changed coordinate population')
        dose_folder = C / f'dose/constant-{dimension}d/u0300000'
        control_c_folder = C / f'dose-cohorts-v1/{dimension}d/u0300000'
        control_c_receipt = read(control_c_folder / 'complete.json')
        if control_c_receipt['fit_receipt_sha256'] != sha256(dose_folder / 'complete.json'):
            raise ValueError('Mismatched continuity control')
        control_c = np.load(control_c_folder / 'continuity.f64.npy')
        for alpha in plan['alphas']:
            key = f'{dimension}d-a{round(alpha * 100):03d}'
            guard('blending', started, candidate=key)
            folder = STUDY / key
            folder.mkdir(exist_ok=False)
            points = np.lib.format.open_memmap(folder / 'coordinates.f32.npy', mode='w+',
                                              dtype=np.float32, shape=direct.shape)
            for begin in range(0, len(points), 16384):
                end = min(begin + 16384, len(points))
                old = direct[begin:end].astype(np.float64)
                points[begin:end] = (old + alpha * (placed[begin:end].astype(np.float64) - old)).astype(np.float32)
            for row in [0, 250000, 1999999, 2000000, 2004999]:
                scalar = np.array([float(direct[row, j]) + alpha *
                                   (float(placed[row, j]) - float(direct[row, j]))
                                   for j in range(dimension)], dtype=np.float32)
                np.testing.assert_array_equal(points[row], scalar)
            if not np.isfinite(points).all():
                raise ValueError('Nonfinite blend')
            points.flush()
            binding = {'dimension': dimension, 'alpha': alpha,
                       'coordinate_sha256': sha256(folder / 'coordinates.f32.npy'),
                       'direct_coordinate_sha256': sha256(direct_folder / 'coordinates.f32.npy'),
                       'placed_coordinate_sha256': sha256(placed_folder / 'coordinates.f32.npy'),
                       'study_contract_sha256': sha256(STUDY / 'contract.json')}
            candidate = {'candidate': key, 'dimension': dimension, 'alpha': alpha,
                         'scores': {}, 'minimum_macro_difference': 1.}
            for panel in ['original250k', 'density2m']:
                guard('scoring', started, candidate=key, panel=panel)
                n = 250000 if panel == 'original250k' else 2000000
                budgets = BUDGETS[panel]
                reference, queries = points[:n], points[2000000:]
                values, ties = map_recall(reference, queries, *truths[panel], 15, budgets)
                witnesses = exhaustive_witnesses(reference, queries, *truths[panel], values, budgets)
                cohort = macros(values, metadata)
                output = folder / panel
                output.mkdir()
                np.save(output / 'recall.f64.npy', values)
                control_folder = dose_folder if panel == 'original250k' else direct_folder
                control_receipt = read(control_folder / 'score.json')
                control_values = np.load(control_folder / 'recall.f64.npy')
                if control_receipt['budgets'] != budgets:
                    raise ValueError('Mismatched control budgets')
                macro_deltas = {field: (np.array(cohort[field]) - control_receipt['cohort_macro'][field]).tolist()
                                for field in cohort}
                candidate['minimum_macro_difference'] = min(candidate['minimum_macro_difference'],
                                                             min(min(v) for v in macro_deltas.values()))
                record = {'status': 'complete', 'binding': binding, 'panel': panel, 'references': n,
                          'queries': 5000, 'budgets': budgets, 'recall': values.mean(axis=0).tolist(),
                          'recall_sha256': sha256(output / 'recall.f64.npy'), 'cohort_macro': cohort,
                          'cohort_macro_differences': macro_deltas, 'boundary_ties': ties,
                          'exhaustive_witnesses': witnesses,
                          'control_score_sha256': sha256(control_folder / 'score.json'),
                          'truth_sha256': control_receipt['truth_sha256'], 'final_test_queries_used': False}
                chosen = [15, 250, 2000] if panel == 'original250k' else budgets
                for budget in chosen:
                    j = budgets.index(budget)
                    differences.append(values[:, j] - control_values[:, j])
                    contrasts.append({'candidate': key, 'dimension': dimension, 'alpha': alpha,
                                      'panel': panel, 'metric': f'recall{budget}',
                                      'direct': float(control_values[:, j].mean()),
                                      'blended': float(values[:, j].mean())})
                if panel == 'original250k':
                    cvalues, diagnostic = continuity(reference, queries, *truths[panel])
                    cwitness = continuity_witnesses(reference, queries, *truths[panel], cvalues)
                    np.save(output / 'continuity.f64.npy', cvalues)
                    record.update(continuity=float(cvalues.mean()), continuity_diagnostic=diagnostic,
                                  continuity_sha256=sha256(output / 'continuity.f64.npy'),
                                  continuity_witnesses=cwitness,
                                  continuity_control_receipt_sha256=sha256(control_c_folder / 'complete.json'))
                    differences.append(cvalues - control_c)
                    contrasts.append({'candidate': key, 'dimension': dimension, 'alpha': alpha,
                                      'panel': panel, 'metric': 'continuity',
                                      'direct': float(control_c.mean()), 'blended': float(cvalues.mean())})
                write_json(output / 'score.json', record)
                candidate['scores'][panel] = {'score': str(output / 'score.json'),
                                              'score_sha256': sha256(output / 'score.json')}
            write_json(folder / 'complete.json', {'status': 'complete', 'binding': binding,
                                                 'scores': candidate['scores'], 'final_test_queries_used': False})
            candidates.append(candidate)
            del points
    guard('paired_comparison', started)
    delta = np.stack(differences, axis=1)
    if delta.shape != (5000, 48):
        raise ValueError('Unexpected contrast count')
    rng = np.random.default_rng(2026101722)
    boot = np.empty((10000, 48))
    for begin in range(0, 10000, 25):
        boot[begin:begin+25] = delta[rng.integers(0, 5000, size=(25, 5000))].mean(axis=1)
    intervals = np.quantile(boot, [.025/48, 1-.025/48], axis=0)
    for i, record in enumerate(contrasts):
        record['difference'] = float(delta[:, i].mean())
        record['family95_interval'] = intervals[:, i].tolist()
    for candidate in candidates:
        rows = [r for r in contrasts if r['candidate'] == candidate['candidate']]
        tight = [r for r in rows if r['metric'] == 'recall15']
        broad = [r for r in rows if r['metric'] in ['recall250', 'recall2000', 'recall16000']]
        c = next(r for r in rows if r['metric'] == 'continuity')
        candidate['screen'] = {
            'both_panel_tight_gain_at_least_1pp': all(r['difference'] >= .01 for r in tight),
            'both_tight_family_lower_above_zero': all(r['family95_interval'][0] > 0 for r in tight),
            'broader_loss_at_most_half_pp': all(r['difference'] >= -.005 for r in broad),
            'all_cohort_macro_loss_at_most_1pp': candidate['minimum_macro_difference'] >= -.01,
            'continuity_loss_at_most_point005': c['difference'] >= -.005,
        }
        candidate['screen_pass'] = all(candidate['screen'].values())
    np.save(STUDY / 'paired-query-differences.f64.npy', delta)
    stored = sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file())
    if stored > .25 * 2**30:
        raise RuntimeError('Storage cap')
    guard('finishing', started)
    write_json(STUDY / 'summary.json', {
        'status': 'complete', 'completed_utc': now(), 'contract_sha256': sha256(STUDY / 'contract.json'),
        'contrasts': contrasts, 'candidates': candidates, 'bootstrap_family_size': 48,
        'paired_query_differences_sha256': sha256(STUDY / 'paired-query-differences.f64.npy'),
        'seconds': time.monotonic() - started, 'stored_bytes_before_summary': stored,
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'interpretation': 'Exploratory follow-up registered after observing full placement; reused development queries; no deployment promotion',
        'final_test_queries_used': False, 'gpu_used': False,
    })
    guard('complete', started)


if __name__ == '__main__':
    def interrupted(*unused):
        raise InterruptedError('CPU experiment interrupted; partial artifacts retained')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        with threadpool_limits(limits=4):
            run()
    except Exception as exc:
        write_json(STUDY / 'error.json', {'status': 'failed', 'updated_utc': now(), 'error': repr(exc)})
        raise
