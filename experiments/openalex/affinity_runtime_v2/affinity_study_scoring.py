"""Fixed panels and paired factorial comparisons for attraction training."""
from pathlib import Path
import sys
import numpy as np

from affinity_study_common import (C, ROOT, STUDY, CAP_CODE, read, now, checked,
    sha256, write_json, case_name, cases, original_projection)
sys.path.insert(0, str(CAP_CODE))
from campaign_native_local_cap import score, BUDGETS
from local_cap_geometry import paired_bootstrap
from campaign_density_score import truth_arrays

METRICS = ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
           'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity']


def load_metrics(folder):
    columns, records = [], {}
    for panel, budgets in BUDGETS.items():
        directory = folder/panel
        record = read(directory/'score.json')
        if record['status'] != 'complete' or record['final_test_queries_used'] or record['budgets'] != budgets:
            raise ValueError('Unqualified attraction comparison input')
        checked(directory/'recall.f64.npy', record['recall_sha256'])
        checked(directory/'continuity.f64.npy', record['continuity_sha256'])
        recall = np.load(directory/'recall.f64.npy')
        cont = np.load(directory/'continuity.f64.npy')
        if recall.shape != (5000, len(budgets)) or cont.shape != (5000,):
            raise ValueError('Wrong per-query measurement shape')
        np.testing.assert_allclose(recall.mean(axis=0), record['recall'], rtol=0, atol=1e-14)
        np.testing.assert_allclose(cont.mean(), record['continuity'], rtol=0, atol=1e-14)
        selected = [15, 250, 2000] if panel == 'original250k' else budgets
        columns.extend([recall[:, budgets.index(k)] for k in selected])
        columns.append(cont)
        records[panel] = record
    values = np.column_stack(columns)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite comparison measurement')
    return values, records


def minimum_cohort_difference(candidate, control):
    return min(float(np.min(np.asarray(candidate[p]['cohort_macro'][field])-control[p]['cohort_macro'][field]))
               for p in BUDGETS for field in ['field', 'decade', 'type'])


def screen(delta, intervals, cohort_minimum):
    checks = {
        'both_tight_gains_at_least_one_pp_with_positive_family_lower':
            all(delta[i] >= .01 and intervals[i][0] > 0 for i in [0, 4]),
        'all_wider_budgets_retained_within_half_pp':
            all(delta[i] >= -.005 for i in [1, 2, 5, 6, 7]),
        'both_continuity_values_retained_within_point005':
            all(delta[i] >= -.005 for i in [3, 8]),
        'all12budget_cohort_macros_retained_within_one_pp': cohort_minimum >= -.01}
    checks = {k: bool(v) for k, v in checks.items()}
    return {**checks, 'passes_against_control': all(checks.values())}


def contrast_arrays(values):
    """Twelve candidate/control contrasts plus two factorial interactions."""
    definitions, arrays = [], []
    for dimension in [2, 3]:
        common = case_name(dimension, 15, False)
        for width, weighted in [(15, True), (300, False), (300, True)]:
            candidate = case_name(dimension, width, weighted)
            for control in [common, f'original-{dimension}d']:
                definitions.append({'kind': 'candidate_vs_control', 'dimension': dimension,
                                    'candidate': candidate, 'control': control})
                arrays.append(values[candidate]-values[control])
    for dimension in [2, 3]:
        names = [case_name(dimension, k, w) for k, w in [(300, True), (300, False), (15, True), (15, False)]]
        arrays.append(values[names[0]]-values[names[1]]-values[names[2]]+values[names[3]])
        definitions.append({'kind': 'width_by_weight_interaction', 'dimension': dimension,
                            'expression': 'weighted300-uniform300-weighted15+uniform15'})
    delta = np.concatenate(arrays, axis=1)
    if delta.shape != (5000, 126):
        raise ValueError('Changed registered factorial contrast family')
    return delta, definitions


def score_snapshot(dimension, width, weighted, updates, plan, metadata, truths, check):
    name = case_name(dimension, width, weighted)
    snapshot = STUDY/'fits'/name/f'u{updates:07d}'
    fit = read(snapshot/'complete.json')
    if (fit['status'] != 'complete' or fit['completed_total'] != updates
        or fit['recipe'] != plan['recipe'] or fit['dimension'] != dimension
        or fit['width'] != width or fit['weighted'] != weighted or fit['final_test_queries_used']
        or fit['study_contract_sha256'] != sha256(STUDY/'contract.json')
        or fit['execution_sha256'] != sha256(STUDY/'execution.json')
        or fit['window_sha256'] != sha256(STUDY/'window.json')
        or fit['panel_contract_sha256'] != sha256(C/'density-2m-v1/contract.json')):
        raise ValueError('Unqualified attraction checkpoint')
    checked(Path(__file__).with_name('train_affinity_study.py'), fit['worker_sha256'])
    for filename, digest in fit['files'].items():
        check()
        checked(snapshot/filename, digest)
    points = np.load(snapshot/'evaluation-density.f32.npy', mmap_mode='r')
    if points.shape != (2005000, dimension) or not np.isfinite(points).all():
        raise ValueError('Changed evaluation shape or coordinate values')
    np.testing.assert_array_equal(original_projection(points), np.load(snapshot/'evaluation.f32.npy'))
    destination = STUDY/'scores'/f'{name}-u{updates:07d}'
    destination.mkdir(parents=True, exist_ok=False)
    binding = {'kind': 'attraction_training', 'dimension': dimension, 'width': width,
        'weighted': weighted, 'recipe': plan['recipe'], 'updates': updates,
        'fit_receipt_sha256': sha256(snapshot/'complete.json'),
        'coordinate_sha256': fit['files']['evaluation-density.f32.npy'],
        'study_contract_sha256': sha256(STUDY/'contract.json')}
    values, records = score(points, destination, binding, metadata, truths, check)
    np.save(destination/'metrics.f64.npy', values)
    write_json(destination/'complete.json', {'status': 'complete', 'completed_utc': now(),
        'binding': binding, 'metrics': METRICS, 'metrics_sha256': sha256(destination/'metrics.f64.npy'),
        'score_sha256': {panel: sha256(destination/panel/'score.json') for panel in BUDGETS},
        'final_test_queries_used': False})
    print({'scored': destination.name, 'recall': {p: records[p]['recall'] for p in BUDGETS}}, flush=True)


def compare(plan, check):
    if plan['bootstrap_family_size'] != 126 or plan['bootstrap_resamples'] != 100000:
        raise ValueError('Unregistered comparison or bootstrap budget')
    values, records, inputs = {}, {}, {}
    for dimension, width, weighted in cases():
        check()
        name = case_name(dimension, width, weighted)
        folder = STUDY/'scores'/f'{name}-u0300000'
        complete = read(folder/'complete.json')
        if (complete['status'] != 'complete' or complete['final_test_queries_used']
            or complete['binding']['study_contract_sha256'] != sha256(STUDY/'contract.json')
            or complete['binding']['updates'] != 300000):
            raise ValueError('Unqualified final comparison endpoint')
        for panel, digest in complete['score_sha256'].items():
            checked(folder/panel/'score.json', digest)
        values[name], records[name] = load_metrics(folder)
        checked(folder/'metrics.f64.npy', complete['metrics_sha256'])
        np.testing.assert_array_equal(values[name], np.load(folder/'metrics.f64.npy'))
        inputs[str(folder/'complete.json')] = sha256(folder/'complete.json')
    for dimension in [2, 3]:
        folder = C/f'native-local-cap-v1/control-{dimension}d'
        for panel in BUDGETS:
            checked(folder/panel/'score.json', plan['input_sha256'][str(folder/panel/'score.json')])
        values[f'original-{dimension}d'], records[f'original-{dimension}d'] = load_metrics(folder)
        for panel in BUDGETS:
            inputs[str(folder/panel/'score.json')] = sha256(folder/panel/'score.json')
    delta, definitions = contrast_arrays(values)
    boot = paired_bootstrap(delta, plan['bootstrap_resamples'], plan['bootstrap_seed'], check)
    intervals = np.quantile(boot, [.025/126, 1-.025/126], axis=0).T
    np.save(STUDY/'paired-query-differences.f64.npy', delta)
    np.save(STUDY/'bootstrap-differences.f64.npy', boot)
    candidates, interactions = {}, []
    for index, definition in enumerate(definitions):
        section = slice(index*9, (index+1)*9)
        difference = delta[:, section].mean(axis=0)
        ci = intervals[section]
        result = {**definition, 'metrics': METRICS, 'difference': difference.tolist(),
                  'family95_intervals': ci.tolist()}
        if definition['kind'] == 'candidate_vs_control':
            candidate, control = definition['candidate'], definition['control']
            minimum = minimum_cohort_difference(records[candidate], records[control])
            result.update({'minimum_cohort_macro_difference': minimum, **screen(difference, ci, minimum)})
            candidates.setdefault(candidate, {'controls': {}})['controls'][control] = result
        else:
            interactions.append(result)
    for candidate in candidates.values():
        candidate['passes_development_screen'] = all(v['passes_against_control'] for v in candidate['controls'].values())
    write_json(STUDY/'comparison.json', {'status': 'complete', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'recipe': plan['recipe'],
        'selection_updates': 300000, 'candidate_results': candidates, 'interactions': interactions,
        'family_size': 126, 'bootstrap_resamples': plan['bootstrap_resamples'],
        'bootstrap_seed': plan['bootstrap_seed'], 'input_receipts_sha256': inputs,
        'worker_sha256': sha256(Path(__file__)),
        'paired_query_sha256': sha256(STUDY/'paired-query-differences.f64.npy'),
        'bootstrap_sha256': sha256(STUDY/'bootstrap-differences.f64.npy'),
        'interpretation': 'Adaptive reused development. Width-by-weight interaction is descriptive evidence, not a promotion rule. No automatic promotion.',
        'final_test_queries_used': False, 'full125m_projection_complete': False})
