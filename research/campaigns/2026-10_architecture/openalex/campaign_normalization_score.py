"""Independent recall/continuity scoring and fixed final normalization contrasts."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
from common import ROOT, disk_guard, sha256, write_json
from prepare_normalization import CAMPAIGN, STUDY
from campaign_score import evaluate
from campaign_density_score import truth_arrays
from continuity_validation import continuity, exhaustive_witnesses
from score_validation import query_metadata


def add_continuity(points, destination, binding, truth):
    started = time.monotonic()
    values, metadata = continuity(points[:250000], points[250000:], *truth)
    witnesses = exhaustive_witnesses(points[:250000], points[250000:], *truth, values)
    np.save(destination / 'continuity.f64.npy', values)
    macros = {}
    rows = query_metadata(ROOT)
    for field in ['field', 'decade', 'type']:
        labels = np.array([row[field] or 'unknown' for row in rows])
        groups = [values[labels == label].mean() for label in np.unique(labels)
                  if np.count_nonzero(labels == label) >= 20]
        macros[field] = float(np.mean(groups))
    write_json(destination / 'continuity.json', {'status': 'complete', **metadata, 'binding': binding,
        'mean': float(values.mean()), 'cohort_macro': macros, 'exhaustive_witnesses': witnesses,
        'values_sha256': sha256(destination / 'continuity.f64.npy'),
        'code_sha256': sha256(Path(__file__).with_name('continuity_validation.py')),
        'truth_sha256': sha256(ROOT / 'validation/source-truth/complete.json'),
        'seconds': time.monotonic() - started, 'final_test_queries_used': False})


def score_snapshot(snapshot, truth):
    receipt = json.loads((snapshot / 'complete.json').read_text())
    if receipt['status'] != 'complete' or receipt['campaign_contract_sha256'] != sha256(STUDY / 'contract.json'):
        raise ValueError('Unqualified objective snapshot')
    path = snapshot / 'evaluation.f32.npy'
    if sha256(path) != receipt['files'][path.name]:
        raise ValueError('Changed objective projection')
    points = np.load(path)
    if points.shape != (255000, receipt['dimension']):
        raise ValueError('Changed evaluation roles')
    binding = {'type': 'normalization', 'dimension': receipt['dimension'], 'arm': receipt['arm'],
        'total_updates': receipt['completed_total'], 'fit_receipt_sha256': sha256(snapshot / 'complete.json'),
        'coordinates_sha256': sha256(path), 'contract_sha256': sha256(STUDY / 'contract.json')}
    if not (snapshot / 'score.json').exists():
        evaluate(points, snapshot, binding)
    if not (snapshot / 'continuity.json').exists():
        add_continuity(points, snapshot, binding, truth)
    write_json(snapshot / 'scoring-complete.json', {'status': 'complete',
        'score_sha256': sha256(snapshot / 'score.json'), 'continuity_sha256': sha256(snapshot / 'continuity.json')})


def practical_control(dimension, truth):
    parent = CAMPAIGN / f'dose/constant-{dimension}d/u0300000'
    receipt = json.loads((parent / 'complete.json').read_text())
    score = json.loads((parent / 'score.json').read_text())
    if receipt['status'] != 'complete' or receipt['completed_total'] != 300000 or score['final_test_queries_used']:
        raise ValueError('Unqualified practical300K control')
    if sha256(parent / 'evaluation.f32.npy') != receipt['files']['evaluation.f32.npy']:
        raise ValueError('Changed practical coordinates')
    if sha256(parent / 'recall.f64.npy') != score['recall_sha256']:
        raise ValueError('Changed practical recall')
    out = STUDY / 'controls' / f'constant-{dimension}d-300k'
    if not (out / 'complete.json').exists():
        out.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(parent / 'recall.f64.npy', out / 'recall.f64.npy')
        write_json(out / 'score.json', score)
        add_continuity(np.load(parent / 'evaluation.f32.npy'), out,
            {'parent_receipt_sha256': sha256(parent / 'complete.json'), 'parent_score_sha256': sha256(parent / 'score.json')}, truth)
        write_json(out / 'complete.json', {'status': 'complete', 'parent': str(parent),
            'parent_score_sha256': sha256(parent / 'score.json'), 'final_test_queries_used': False})
    return out


def load_values(folder):
    score = json.loads((folder / 'score.json').read_text())
    cont = json.loads((folder / 'continuity.json').read_text())
    if (score['status'] != 'complete' or cont['status'] != 'complete'
        or score['final_test_queries_used'] or cont['final_test_queries_used']
        or score['truth_sha256'] != cont['truth_sha256']):
        raise ValueError('Mismatched development measurements')
    if sha256(folder / 'recall.f64.npy') != score['recall_sha256'] or sha256(folder / 'continuity.f64.npy') != cont['values_sha256']:
        raise ValueError('Changed per-query metrics')
    recall = np.load(folder / 'recall.f64.npy')
    values = np.column_stack([recall[:, [score['budgets'].index(b) for b in [15, 250, 2000]]],
        np.load(folder / 'continuity.f64.npy')])
    return score, cont, values


def compare(plan):
    differences, keys, results = [], [], {}
    for dimension in [2, 3]:
        candidate_path = STUDY / f'fits/learned_logit-{dimension}d/u0300000'
        candidate, candidate_cont, candidate_values = load_values(candidate_path)
        controls = {arm: STUDY / f'fits/{arm}-{dimension}d/u0300000' for arm in ['plain_bce', 'fixed_logit']}
        controls['original_constant_300k'] = STUDY / f'controls/constant-{dimension}d-300k'
        result = {'candidate': {'recall': candidate['recall'], 'budgets': candidate['budgets'],
            'continuity': candidate_cont['mean'], 'unique_reference_positions': candidate['unique_reference_positions'],
            'score_sha256': sha256(candidate_path / 'score.json')}, 'controls': {}}
        for name, path in controls.items():
            control, control_cont, control_values = load_values(path)
            if candidate['truth_sha256'] != control['truth_sha256'] or candidate['budgets'] != control['budgets']:
                raise ValueError('Mismatched comparison instrument')
            delta = candidate_values - control_values
            differences.append(delta); keys.append((str(dimension), name))
            indices = [candidate['budgets'].index(b) for b in [250, 2000]]
            wider = all(candidate['recall'][i] - control['recall'][i] >= -.005 for i in indices)
            cohorts = all(np.min(np.array(candidate['cohort_macro'][field]) - control['cohort_macro'][field]) >= -.01
                          for field in ['field', 'decade', 'type'])
            continuity_ok = candidate_cont['mean'] - control_cont['mean'] >= -.005
            result['controls'][name] = {'recall': control['recall'], 'continuity': control_cont['mean'],
                'difference': delta.mean(axis=0).tolist(), 'metrics': ['B15', 'B250', 'B2000', 'continuity'],
                'wider_retained': wider, 'all8budget_cohort_macros_retained': cohorts,
                'continuity_retained': continuity_ok, 'score_sha256': sha256(path / 'score.json')}
        results[str(dimension)] = result
    delta = np.stack(differences, axis=1)
    rng = np.random.default_rng(plan['selection']['bootstrap_seed'])
    boot = np.empty((10000, len(keys), 4), dtype=np.float64)
    for begin in range(0, len(boot), 50):
        draw = rng.integers(0, len(delta), size=(50, len(delta)))
        boot[begin:begin + 50] = delta[draw].mean(axis=1)
    for i, (dimension, name) in enumerate(keys):
        row = results[dimension]['controls'][name]
        row['family95_ci'] = np.quantile(boot[:, i], [.025 / 24, 1 - .025 / 24], axis=0).T.tolist()
        row['passes_against_control'] = (row['difference'][0] >= .01 and row['family95_ci'][0][0] > 0
            and row['wider_retained'] and row['all8budget_cohort_macros_retained'] and row['continuity_retained'])
    for result in results.values():
        result['passes_screen'] = all(row['passes_against_control'] for row in result['controls'].values())
    write_json(STUDY / 'comparison.json', {'status': 'complete', 'results': results,
        'contract_sha256': sha256(STUDY / 'contract.json'), 'family_contrasts': 24,
        'uncertainty': '10000 paired query bootstraps, conditional on fixed parent trajectories and reused development queries',
        'code_sha256': sha256(Path(__file__)), 'final_test_queries_used': False,
        'completed_utc': datetime.now(timezone.utc).isoformat(), 'full125m_projection_complete': False})


def run():
    plan = json.loads((STUDY / 'contract.json').read_text())
    deadline = datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp()
    truth = truth_arrays(ROOT / 'validation/source-truth')
    failures = {}
    while time.time() < deadline:
        disk_guard(ROOT)
        terminal = (STUDY / 'gpu-queue-terminal.json').exists()
        for dimension in [2, 3]:
            if (CAMPAIGN / f'dose/constant-{dimension}d/u0300000/score.json').exists():
                practical_control(dimension, truth)
            for arm in plan['arms']:
                for milestone in plan['milestones_total_updates']:
                    snapshot = STUDY / f'fits/{arm}-{dimension}d/u{milestone:07d}'
                    if (snapshot / 'complete.json').exists() and not (snapshot / 'scoring-complete.json').exists() and str(snapshot) not in failures:
                        try:
                            score_snapshot(snapshot, truth)
                        except Exception as exc:
                            failures[str(snapshot)] = repr(exc)
                            write_json(snapshot / 'scoring-error.json', {'status': 'failed', 'error': repr(exc)})
        ready = all((STUDY / f'fits/{arm}-{dimension}d/u0300000/scoring-complete.json').exists()
                    for arm in plan['arms'] for dimension in [2, 3])
        controls_ready = all((STUDY / f'controls/constant-{dimension}d-300k/complete.json').exists() for dimension in [2, 3])
        if ready and controls_ready:
            compare(plan)
            write_json(STUDY / 'scoring-progress.json', {'status': 'complete', 'pid': os.getpid(), 'failures': failures}); return
        write_json(STUDY / 'scoring-progress.json', {'status': 'incomplete' if terminal else 'watching',
            'pid': os.getpid(), 'failures': failures, 'updated_utc': datetime.now(timezone.utc).isoformat()})
        if terminal:
            return
        time.sleep(5)


if __name__ == '__main__':
    run()
