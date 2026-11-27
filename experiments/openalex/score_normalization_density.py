"""Prospective dense-reference supplement; original normalization gates stay intact."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
from pathlib import Path
import signal
import time
import numpy as np

from normalization_density_common import (C, ROOT, STUDY, NORMAL, ARMS, PANEL,
    read, checked, sha256, write_json, qualify_code, qualify_models, load_panel,
    original_paths, dense_paths, guard, now)
from campaign_density_score import truth_arrays, exhaustive_witnesses as recall_witnesses
from campaign_normalization_score import load_values
from continuity_validation import continuity, exhaustive_witnesses as continuity_witnesses
from score_validation import map_recall, query_metadata


def macros(values, rows):
    result = {}
    for field in ['field', 'decade', 'type']:
        labels = np.array([row[field] or 'unknown' for row in rows])
        groups = [values[labels == label].mean(axis=0) for label in np.unique(labels)
                  if np.count_nonzero(labels == label) >= 20]
        if not groups:
            raise ValueError('No qualified cohort')
        result[field] = np.mean(groups, axis=0).tolist()
    return result


def bootstrap(delta, draws, seed, check=lambda: None):
    """One paired query draw shared by every contrast; bounded-memory counts."""
    rng = np.random.default_rng(seed)
    shape = delta.shape[1:]
    flat = np.asarray(delta, dtype=np.float64).reshape(len(delta), -1)
    result = np.empty((draws, *shape), dtype=np.float64)
    for begin in range(0, draws, 100):
        check()
        size = min(100, draws-begin)
        sample = rng.integers(0, len(delta), size=(size, len(delta)))
        counts = np.bincount((sample + np.arange(size)[:, None]*len(delta)).ravel(),
                             minlength=size*len(delta)).reshape(size, len(delta))
        result[begin:begin+size] = (counts @ flat / len(delta)).reshape(size, *shape)
    return result


def gates(delta, intervals, cohort_ok, original_pass):
    tight = all(delta[i] >= .01 and intervals[i][0] > 0 for i in [0, 4])
    wide = all(delta[i] >= -.005 for i in [1, 2, 5, 6, 7])
    cont = all(delta[i] >= -.005 for i in [3, 8])
    return {'both_panels_tight_gain': bool(tight), 'both_panels_wider_retained': bool(wide),
            'both_continuity_retained': bool(cont), 'all12budget_cohort_macros_retained': bool(cohort_ok),
            'original_screen_pass': bool(original_pass),
            'passes_against_control': bool(original_pass and tight and wide and cont and cohort_ok)}


def evaluate(arm, dimension, plan, truth, old_truth, rows, check):
    check()
    name = f'{arm}-{dimension}d'
    path, receipt_path = dense_paths(arm, dimension)
    receipt = read(receipt_path)
    if (receipt['status'] != 'complete' or receipt['final_test_queries_used']
        or receipt['panel_contract_sha256'] != sha256(PANEL / 'contract.json')
        or receipt['dimension'] != dimension):
        raise ValueError('Unqualified dense coordinates')
    checked(path, receipt['coordinate_sha256'])
    points = np.load(path, mmap_mode='r')
    if points.shape != (2005000, dimension) or not np.isfinite(points).all():
        raise ValueError('Dense coordinate roles changed')
    old_path, original_folder = original_paths(arm, dimension)
    old = np.load(old_path)
    original, original_cont, original_values = load_values(original_folder)
    if original['truth_sha256'] != sha256(ROOT / 'validation/source-truth/complete.json'):
        raise ValueError('Changed original truth')
    np.testing.assert_array_equal(points[:250000], old[:250000])
    np.testing.assert_array_equal(points[2000000:], old[250000:])
    prefix, _ = map_recall(points[:250000], points[2000000:], *old_truth, 15, [15, 250, 2000])
    np.testing.assert_array_equal(prefix, original_values[:, :3])
    check()
    budgets = plan['map_budgets']
    values, ties = map_recall(points[:2000000], points[2000000:], *truth, 15, budgets)
    witness = recall_witnesses(points[:2000000], points[2000000:], *truth, values, budgets)
    check()
    cont, cont_meta = continuity(points[:2000000], points[2000000:], *truth)
    cont_witness = continuity_witnesses(points[:2000000], points[2000000:], *truth, cont)
    check()
    destination = STUDY / 'scores' / name
    destination.mkdir(parents=True, exist_ok=False)
    np.save(destination / 'recall.f64.npy', values)
    np.save(destination / 'continuity.f64.npy', cont)
    binding = {'map_receipt_sha256': sha256(receipt_path), 'coordinate_sha256': sha256(path),
        'original_score_sha256': sha256(original_folder / 'score.json'),
        'original_continuity_sha256': sha256(original_folder / 'continuity.json'),
        'original_coordinates_sha256': sha256(old_path), 'dimension': dimension, 'arm': arm,
        'study_contract_sha256': sha256(STUDY / 'contract.json'),
        'metadata_sha256': sha256(ROOT / 'validation/query-metadata.json'),
        'truth_sha256': sha256(PANEL / 'source-truth/complete.json')}
    score = {'status': 'complete', 'binding': binding, 'budgets': budgets,
        'references': 2000000, 'queries': 5000, 'source_k': 15,
        'recall': values.mean(axis=0).tolist(), 'cohort_macro': macros(values, rows),
        'boundary_ties': ties, 'exhaustive_witnesses': witness,
        'recall_sha256': sha256(destination / 'recall.f64.npy'),
        'original_prefix_per_query_recall_byte_exact': True, 'final_test_queries_used': False}
    continuity_score = {'status': 'complete', 'binding': binding, **cont_meta,
        'mean': float(cont.mean()), 'cohort_macro': macros(cont, rows),
        'values_sha256': sha256(destination / 'continuity.f64.npy'),
        'exhaustive_witnesses': cont_witness, 'final_test_queries_used': False}
    write_json(destination / 'score.json', score)
    write_json(destination / 'continuity.json', continuity_score)
    write_json(destination / 'complete.json', {'status': 'complete', 'completed_utc': now(),
        'score_sha256': sha256(destination / 'score.json'),
        'continuity_sha256': sha256(destination / 'continuity.json')})
    print({'scored': name, 'recall': score['recall'], 'continuity': continuity_score['mean']}, flush=True)
    return {'original': original, 'original_continuity': original_cont, 'dense': score,
            'dense_continuity': continuity_score,
            'values': np.column_stack([original_values, values, cont]),
            'receipt_sha256': sha256(destination / 'complete.json')}


def compare(results, plan, check):
    original = read(NORMAL / 'comparison.json')
    family = plan['supplementary_joint_family']
    differences, keys = [], []
    for dimension in [2, 3]:
        candidate = results[f'learned_logit-{dimension}d']
        for arm in plan['controls']:
            differences.append(candidate['values'] - results[f'{arm}-{dimension}d']['values'])
            keys.append((dimension, arm))
    delta = np.stack(differences, axis=1)
    if delta.shape != (5000, 6, 9) or family['contrasts'] != 54:
        raise ValueError('Changed comparison family')
    boot = bootstrap(delta, family['bootstrap_draws'], family['bootstrap_seed'], check)
    np.save(STUDY / 'bootstrap-differences.f64.npy', boot)
    intervals = np.quantile(boot, [.025/54, 1-.025/54], axis=0)
    compared = {str(d): {'controls': {}} for d in [2, 3]}
    for i, (dimension, arm) in enumerate(keys):
        candidate, control = results[f'learned_logit-{dimension}d'], results[f'{arm}-{dimension}d']
        cohort_ok = all(np.min(np.asarray(candidate[panel]['cohort_macro'][field])
                              - control[panel]['cohort_macro'][field]) >= -.01
                        for panel in ['original', 'dense'] for field in ['field', 'decade', 'type'])
        mean, ci = delta[:, i].mean(axis=0), intervals[:, i].T
        compared[str(dimension)]['controls'][arm] = {
            'metrics': family['metrics_per_comparison'], 'difference': mean.tolist(), 'family95_ci': ci.tolist(),
            **gates(mean, ci, cohort_ok, original['results'][str(dimension)]['passes_screen'])}
    for row in compared.values():
        row['passes_supplementary_screen'] = all(c['passes_against_control'] for c in row['controls'].values())
    write_json(STUDY / 'comparison.json', {'status': 'complete', 'results': compared,
        'study_contract_sha256': sha256(STUDY / 'contract.json'),
        'original_comparison_sha256': sha256(NORMAL / 'comparison.json'),
        'projection_complete_sha256': sha256(STUDY / 'projection-complete.json'),
        'input_admission_sha256': sha256(STUDY / 'input-admission.json'),
        'endpoint_receipts_sha256': {name: row['receipt_sha256'] for name, row in results.items()},
        'bootstrap_sha256': sha256(STUDY / 'bootstrap-differences.f64.npy'),
        'family': family, 'interpretation': 'Adaptive development stress; original study gates unchanged; no automatic promotion',
        'final_test_queries_used': False, 'full125m_projection_complete': False, 'completed_utc': now()})


def run():
    started = time.monotonic()
    plan = qualify_code()
    check = lambda: guard(started, plan['cpu_scoring_elapsed_cap_seconds'])
    if qualify_models() != read(STUDY / 'input-admission.json')['model_inputs_sha256']:
        raise ValueError('Final inputs changed after admission')
    projection = read(STUDY / 'projection-complete.json')
    if projection['status'] != 'complete' or projection['input_admission_sha256'] != sha256(STUDY / 'input-admission.json'):
        raise ValueError('Unqualified projection stage')
    for name, digest in projection['map_receipt_sha256'].items():
        checked(STUDY / 'maps' / name / 'complete.json', digest)
    _, refs, queries = load_panel()
    rows = query_metadata(ROOT)
    np.testing.assert_array_equal([row['store_row'] for row in rows], queries)
    truth = truth_arrays(PANEL / 'source-truth', nested=True)
    old_truth = truth_arrays(ROOT / 'validation/source-truth')
    results = {}
    for dimension in [2, 3]:
        for arm in [*ARMS, 'original_constant_300k']:
            results[f'{arm}-{dimension}d'] = evaluate(arm, dimension, plan, truth, old_truth, rows, check)
            write_json(STUDY / 'scoring-progress.json', {'status': 'scoring', 'completed': list(results),
                'pid': os.getpid(), 'seconds': time.monotonic()-started, 'updated_utc': now()})
    compare(results, plan, check)
    check()
    write_json(STUDY / 'scoring-complete.json', {'status': 'complete', 'seconds': time.monotonic()-started,
        'comparison_sha256': sha256(STUDY / 'comparison.json'), 'completed_utc': now()})


if __name__ == '__main__':
    def stop(*unused):
        raise InterruptedError('Scoring stopped; partial results retained')
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        run()
    except Exception as exc:
        write_json(STUDY / 'scoring-error.json', {'status': 'failed', 'error': repr(exc), 'updated_utc': now()})
        raise
