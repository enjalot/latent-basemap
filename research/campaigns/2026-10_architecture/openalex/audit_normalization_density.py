"""Independent metric and bootstrap audit of the normalization density supplement."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import resource
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
sys.path.insert(0, str(C/'normalization-density-code-v1'))
from normalization_density_common import (STUDY, NORMAL, ROOT, PANEL, ARMS, read, now, checked,
    sha256, write_json, qualify_code, qualify_models, original_paths, dense_paths)
from campaign_density_score import truth_arrays, exhaustive_witnesses as recall_witnesses
from continuity_validation import exhaustive_witnesses as continuity_witnesses
from common import disk_guard


def metrics(folder, reference, queries, metadata, truth, truth_receipt, budgets):
    score, cont = read(folder/'score.json'), read(folder/'continuity.json')
    if (score['status'] != 'complete' or cont['status'] != 'complete'
        or score['final_test_queries_used'] or cont['final_test_queries_used']
        or score['budgets'] != budgets):
        raise ValueError('Changed normalization evaluation scope')
    source_digest = score.get('truth_sha256', score.get('binding', {}).get('truth_sha256'))
    continuity_digest = cont.get('truth_sha256', cont.get('binding', {}).get('truth_sha256'))
    checked(truth_receipt, source_digest)
    if source_digest != continuity_digest:
        raise ValueError('Recall and continuity use different truth')
    checked(folder/'recall.f64.npy', score['recall_sha256'])
    checked(folder/'continuity.f64.npy', cont['values_sha256'])
    values, continuity = np.load(folder/'recall.f64.npy'), np.load(folder/'continuity.f64.npy')
    assert values.shape == (5000, len(budgets)) and continuity.shape == (5000,)
    assert np.isfinite(values).all() and np.isfinite(continuity).all()
    np.testing.assert_allclose(values.mean(axis=0), score['recall'], atol=1e-14, rtol=0)
    np.testing.assert_allclose(continuity.mean(), cont['mean'], atol=1e-14, rtol=0)
    for field in ['field', 'decade', 'type']:
        labels = np.array([row[field] or 'unknown' for row in metadata])
        groups = [np.flatnonzero(labels == key) for key in sorted(set(labels)) if np.count_nonzero(labels == key) >= 20]
        np.testing.assert_allclose(np.mean([values[g].mean(axis=0) for g in groups], axis=0), score['cohort_macro'][field], atol=1e-14, rtol=0)
        np.testing.assert_allclose(np.mean([continuity[g].mean() for g in groups]), cont['cohort_macro'][field], atol=1e-14, rtol=0)
    witness = {'recall': recall_witnesses(reference, queries, *truth, values, budgets),
               'continuity': continuity_witnesses(reference, queries, *truth, continuity)}
    chosen = [15, 250, 2000] if len(budgets) == 8 else budgets
    return np.column_stack([values[:, [budgets.index(k) for k in chosen]], continuity]), score, cont, witness


def run():
    started = time.monotonic()
    deadline = min(time.time()+300, 1792283127)
    if (STUDY/'result-audit.json').exists() or (STUDY/'result-audit-error.json').exists():
        raise FileExistsError('Previous density audit exists')
    def check():
        disk_guard(ROOT)
        if time.time() >= deadline:
            raise TimeoutError('Density audit elapsed budget')
        available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
        if available < 16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 8*2**30:
            raise MemoryError('Density audit host budget')
    plan = qualify_code()
    result = read(STUDY/'comparison.json')
    if result['status'] != 'complete' or result['final_test_queries_used']:
        raise ValueError('Density comparison is incomplete')
    if result['family'] != plan['supplementary_joint_family'] or result['family']['bootstrap_draws'] != 50000:
        raise ValueError('Changed density comparison family')
    for name, key in [('contract.json', 'study_contract_sha256'), ('projection-complete.json', 'projection_complete_sha256'),
                      ('input-admission.json', 'input_admission_sha256')]:
        checked(STUDY/name, result[key])
    checked(NORMAL/'comparison.json', result['original_comparison_sha256'])
    original = read(NORMAL/'comparison.json')
    original_audit = read(NORMAL/'comparison-audit.json')
    if original_audit['status'] != 'passed' or original_audit['comparison_sha256'] != sha256(NORMAL/'comparison.json'):
        raise ValueError('Original family audit missing')
    if qualify_models() != read(STUDY/'input-admission.json')['model_inputs_sha256']:
        raise ValueError('Final model inputs changed')
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(PANEL/'query_source_rows.u32.npy'))
    old_truth, dense_truth = truth_arrays(ROOT/'validation/source-truth'), truth_arrays(PANEL/'source-truth', nested=True)
    values, records, witnesses = {}, {}, {}
    for dimension in [2, 3]:
        for arm in [*ARMS, 'original_constant_300k']:
            check()
            name = f'{arm}-{dimension}d'
            path, receipt_path = dense_paths(arm, dimension)
            receipt = read(receipt_path)
            checked(path, receipt['coordinate_sha256'])
            points = np.load(path, mmap_mode='r')
            assert points.shape == (2005000, dimension) and np.isfinite(points).all()
            old_path, old_folder = original_paths(arm, dimension)
            old = np.load(old_path)
            np.testing.assert_array_equal(points[:250000], old[:250000])
            np.testing.assert_array_equal(points[2000000:], old[250000:])
            dense_folder = STUDY/'scores'/name
            checked(dense_folder/'complete.json', result['endpoint_receipts_sha256'][name])
            scored = read(dense_folder/'complete.json')
            for filename, key in [('score.json', 'score_sha256'), ('continuity.json', 'continuity_sha256')]:
                checked(dense_folder/filename, scored[key])
            binding = read(dense_folder/'score.json')['binding']
            if (binding['map_receipt_sha256'] != sha256(receipt_path) or binding['coordinate_sha256'] != sha256(path)
                or binding['original_score_sha256'] != sha256(old_folder/'score.json')
                or binding['original_continuity_sha256'] != sha256(old_folder/'continuity.json')
                or binding['original_coordinates_sha256'] != sha256(old_path)):
                raise ValueError('Changed endpoint bindings')
            ov, oscore, oc, ow = metrics(old_folder, old[:250000], old[250000:], metadata, old_truth,
                ROOT/'validation/source-truth/complete.json', [15, 30, 50, 100, 250, 500, 1000, 2000])
            dv, dscore, dc, dw = metrics(dense_folder, points[:2000000], points[2000000:], metadata, dense_truth,
                PANEL/'source-truth/complete.json', [15, 250, 2000, 16000])
            values[name] = np.column_stack([ov, dv])
            records[name] = {'original': oscore, 'dense': dscore}
            witnesses[name] = {'original': ow, 'dense': dw, 'old_coordinates_byte_exact': True}
    differences, keys = [], []
    for dimension in [2, 3]:
        for control in plan['controls']:
            differences.append(values[f'learned_logit-{dimension}d']-values[f'{control}-{dimension}d'])
            keys.append((str(dimension), control))
    delta = np.stack(differences, axis=1)
    assert delta.shape == (5000, 6, 9) and result['family']['contrasts'] == 54
    saved_path = STUDY/'bootstrap-differences.f64.npy'
    checked(saved_path, result['bootstrap_sha256'])
    saved = np.load(saved_path)
    assert saved.shape == (50000, 6, 9)
    independent = np.empty_like(saved)
    rng = np.random.default_rng(plan['supplementary_joint_family']['bootstrap_seed'])
    for begin in range(0, 50000, 25):
        check()
        rows = rng.integers(0, 5000, size=(25, 5000))
        independent[begin:begin+25] = delta[rows].mean(axis=1)
    np.testing.assert_allclose(independent, saved, atol=2e-14, rtol=0)
    ci = np.quantile(independent, [.025/54, 1-.025/54], axis=0)
    for index, (dimension, control) in enumerate(keys):
        candidate_name, control_name = f'learned_logit-{dimension}d', f'{control}-{dimension}d'
        row = result['results'][dimension]['controls'][control]
        mean, interval = delta[:, index].mean(axis=0), ci[:, index].T
        np.testing.assert_allclose(mean, row['difference'], atol=1e-14, rtol=0)
        np.testing.assert_allclose(interval, row['family95_ci'], atol=2e-14, rtol=0)
        cohort = min(float(np.min(np.array(records[candidate_name][p]['cohort_macro'][f])-records[control_name][p]['cohort_macro'][f]))
                     for p in ['original', 'dense'] for f in ['field', 'decade', 'type']) >= -.01
        expected = {'both_panels_tight_gain': all(mean[i] >= .01 and interval[i][0] > 0 for i in [0, 4]),
            'both_panels_wider_retained': min(mean[i] for i in [1, 2, 5, 6, 7]) >= -.005,
            'both_continuity_retained': min(mean[i] for i in [3, 8]) >= -.005,
            'all12budget_cohort_macros_retained': cohort,
            'original_screen_pass': original['results'][dimension]['passes_screen']}
        expected['passes_against_control'] = all(expected.values())
        for key, value in expected.items():
            assert bool(value) == row[key], (dimension, control, key)
    for row in result['results'].values():
        assert all(x['passes_against_control'] for x in row['controls'].values()) == row['passes_supplementary_screen']
    check()
    write_json(STUDY/'result-audit.json', {'status': 'passed', 'completed_utc': now(),
        'comparison_sha256': sha256(STUDY/'comparison.json'), 'contract_sha256': sha256(STUDY/'contract.json'),
        'original_comparison_audit_sha256': sha256(NORMAL/'comparison-audit.json'),
        'all8_endpoints_both_panel_witnesses': witnesses, 'bootstrap_draws': 50000, 'family_size': 54,
        'maximum_bootstrap_floating_order_error': float(np.max(abs(independent-saved))),
        'all_decisions_replayed': True,
        'supplement_pass_dimensions': [d for d in ['2', '3'] if result['results'][d]['passes_supplementary_screen']],
        'seconds': time.monotonic()-started, 'worker_sha256': sha256(Path(__file__)),
        'final_test_queries_used': False})
    print({'audit': str(STUDY/'result-audit.json'), 'seconds': time.monotonic()-started}, flush=True)


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except BaseException as exc:
        if not (STUDY/'result-audit-error.json').exists():
            write_json(STUDY/'result-audit-error.json', {'status': 'failed', 'error': repr(exc),
                'worker_sha256': sha256(Path(__file__)), 'updated_utc': now()})
        raise
