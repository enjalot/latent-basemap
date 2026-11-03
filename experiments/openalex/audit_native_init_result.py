"""Independent placement, metric, paired-bootstrap and decision audit for the initialization study."""
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
sys.path.insert(0, str(C/'native-init-tsne-code-v2'))
from native_init_tsne_common import (STUDY, ROOT, PARENT, BASELINE, read, now, checked,
    qualified, sha256, write_json, resource_reason)
from campaign_density_score import truth_arrays, exhaustive_witnesses
from continuity_validation import exhaustive_witnesses as continuity_witnesses

BUDGETS = {'original250k': [15, 30, 50, 100, 250, 500, 1000, 2000],
           'density2m': [15, 250, 2000, 16000]}


def explicit_bootstrap(values, draws, seed, check=lambda: None):
    rng = np.random.default_rng(seed)
    output = np.empty((draws, values.shape[1]), dtype=np.float64)
    for begin in range(0, draws, 25):
        check()
        count = min(25, draws-begin)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        output[begin:begin+count] = values[indices].mean(axis=1)
    return output


def screen(direct, pca):
    d, p = direct['difference'], pca['difference']
    return [all(d[k] >= .01 and direct['family95_intervals'][k][0] > 0 for k in [0, 4]),
            min(d[k] for k in [1, 2, 5, 6, 7]) >= -.005,
            min(d[k] for k in [3, 8]) >= -.005,
            direct['minimum_cohort_macro_difference'] >= -.01,
            min(p[k] for k in [0, 4]) >= -.005,
            all(p[k] >= .01 and pca['family95_intervals'][k][0] > 0 for k in [2, 7])]


def scalar_placement(similarity, neighbors, anchors, bandwidth):
    positions = anchors[neighbors].astype(np.float64)
    weights = np.array([np.exp((float(value)-float(similarity[0]))/.05) for value in similarity])
    weights /= sum(weights)
    density = np.array([sum(weights[j]*np.exp(-sum((positions[j]-point)**2)/(2*bandwidth**2))
                            for j in range(30)) for point in positions])
    center = positions[int(density.argmax())].copy()
    for _ in range(3):
        local = np.array([weights[j]*np.exp(-sum((positions[j]-center)**2)/(2*bandwidth**2)) for j in range(30)])
        center = sum(local[j]*positions[j] for j in range(30))/sum(local)
    return center.astype(np.float32)


def verify_metrics(folder, points, metadata, truths, check):
    selected, records, witness_records = [], {}, {}
    for panel, budgets in BUDGETS.items():
        check()
        target = folder/panel
        record = read(target/'score.json')
        n = 250000 if panel == 'original250k' else 2000000
        if (record['status'] != 'complete' or record['final_test_queries_used'] or
            record['references'] != n or record['queries'] != 5000 or record['budgets'] != budgets):
            raise ValueError('Changed scoring scope')
        source = ROOT/'validation/source-truth' if panel == 'original250k' else C/'density-2m-v1/source-truth'
        checked(source/'complete.json', record['truth_sha256'])
        checked(target/'recall.f64.npy', record['recall_sha256'])
        checked(target/'continuity.f64.npy', record['continuity_sha256'])
        values, cont = np.load(target/'recall.f64.npy'), np.load(target/'continuity.f64.npy')
        assert values.shape == (5000, len(budgets)) and cont.shape == (5000,)
        assert np.isfinite(values).all() and np.isfinite(cont).all()
        np.testing.assert_allclose(values.mean(axis=0), record['recall'], atol=1e-14, rtol=0)
        np.testing.assert_allclose(cont.mean(), record['continuity'], atol=1e-14, rtol=0)
        for field in ['field', 'decade', 'type']:
            labels = np.array([r[field] or 'unknown' for r in metadata])
            groups = [np.flatnonzero(labels == value) for value in sorted(set(labels))
                      if sum(labels == value) >= 20]
            np.testing.assert_allclose(np.mean([values[g].mean(axis=0) for g in groups], axis=0),
                                       record['cohort_macro'][field], atol=1e-14, rtol=0)
            np.testing.assert_allclose(np.mean([cont[g].mean() for g in groups]),
                                       record['continuity_cohort_macro'][field], atol=1e-14, rtol=0)
        witness_records[panel] = {
            'recall': exhaustive_witnesses(points[:n], points[2000000:], *truths[panel], values, budgets),
            'continuity': continuity_witnesses(points[:n], points[2000000:], *truths[panel], cont)}
        chosen = [15, 250, 2000] if panel == 'original250k' else budgets
        selected.extend(values[:, budgets.index(k)] for k in chosen)
        selected.append(cont)
        records[panel] = record
    return np.stack(selected, axis=1), records, witness_records


def run():
    started = time.monotonic()
    audit_deadline = time.time()+300
    plan = qualified()
    window = read(STUDY/'window.json')
    deadline = min(audit_deadline, window['deadline_timestamp'], 1792283127)
    output = STUDY/'result-audit.json'
    if output.exists():
        raise FileExistsError(output)
    def check():
        reason = resource_reason(deadline, rss_gib=8)
        if reason:
            raise RuntimeError(reason)
    result = read(STUDY/'summary.json')
    assert result['status'] in ['complete', 'incomplete'] and result['candidates']
    checked(STUDY/'contract.json', result['contract_sha256'])
    fit_binding = read(STUDY/'fit/contract.json')
    checked(STUDY/'contract.json', fit_binding['study_contract_sha256'])
    checked(STUDY/'window.json', fit_binding['window_sha256'])
    checked(C/'native-init-tsne-code-v2/fit_native_init_tsne.py', fit_binding['worker_sha256'])
    checked(STUDY/'initialization.f32.npy', fit_binding['initialization_sha256'])
    assert fit_binding['gradient_descent_params'] == read(STUDY/'binding-audit.json')['all_gradient_descent_settings_identical_to_PCA_control']
    assert fit_binding['fresh_optimizer'] and not fit_binding['final_test_queries_used']
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    direct_path = C/'density-300k-v1/maps/2m-constant-2d-300000/coordinates.f32.npy'
    direct_folder = C/'native-local-cap-v1/control-2d'
    checked(direct_path, read(direct_folder/'original250k/score.json')['binding']['coordinate_sha256'])
    direct, direct_records, direct_witnesses = verify_metrics(direct_folder, np.load(direct_path), metadata, truths, check)
    available = [iteration for iteration in plan['milestones_total_iterations'] if (STUDY/f'fit/i{iteration:05d}/complete.json').exists()]
    assert available == [r['iterations'] for r in result['candidates']]
    deltas, audits = [], []
    nearest = np.load(BASELINE/'placement-search/nearest.u32.npy', mmap_mode='r')
    similarity = np.load(BASELINE/'placement-search/cosine.f32.npy', mmap_mode='r')
    for row in result['candidates']:
        check()
        iteration = row['iterations']
        folder = STUDY/f'fit/i{iteration:05d}'
        fit, placement = read(folder/'complete.json'), read(folder/'placement.json')
        assert placement['rule'] == 'mode30_tau005_nojitter' and not placement['final_test_queries_used']
        for key, value in fit_binding.items():
            assert fit[key] == value
        assert fit['status'] == placement['status'] == 'complete' and fit['completed_iterations'] == iteration
        checked(folder/'complete.json', placement['fit_receipt_sha256'])
        checked(BASELINE/'placement-search/complete.json', placement['search_receipt_sha256'])
        checked(folder/'anchors.f32.npy', fit['coordinate_sha256'])
        checked(folder/'coordinates.f32.npy', placement['coordinate_sha256'])
        anchors, points = np.load(folder/'anchors.f32.npy'), np.load(folder/'coordinates.f32.npy')
        assert anchors.shape == (2000000, 2) and points.shape == (2005000, 2)
        assert np.isfinite(anchors).all() and np.isfinite(points).all()
        anchor64 = anchors.astype(np.float64)
        spacing = cKDTree(anchor64).query(anchor64, k=2, workers=4)[0][:, 1]
        np.testing.assert_equal(2*float(np.median(spacing)), placement['bandwidth'])
        witness_rows = sorted(set([0, 1, 271, 250000, 1999999, 2000000, 2004999]+
            np.random.default_rng(2026101735+iteration).choice(2005000, 16, replace=False).tolist()))
        for index in witness_rows:
            np.testing.assert_allclose(points[index], scalar_placement(similarity[index], nearest[index], anchors,
                placement['bandwidth']), atol=1e-7, rtol=1e-7)
        values, records, witnesses = verify_metrics(STUDY/f'scores/native-i{iteration:05d}', points, metadata, truths, check)
        pca_path = PARENT/f'i{iteration:05d}/placed/evaluation-density.f32.npy'
        pca, pca_records, pca_witnesses = verify_metrics(STUDY/f'scores/pca-i{iteration:05d}', np.load(pca_path), metadata, truths, check)
        for panel in BUDGETS:
            checked(STUDY/f'scores/native-i{iteration:05d}'/panel/'score.json', row['score_sha256'][panel])
            assert records[panel]['binding']['placement_receipt_sha256'] == sha256(folder/'placement.json')
            assert records[panel]['binding']['coordinate_sha256'] == placement['coordinate_sha256']
            assert pca_records[panel]['binding']['coordinate_sha256'] == sha256(pca_path)
            np.testing.assert_array_equal(np.load(STUDY/f'scores/pca-i{iteration:05d}'/panel/'recall.f64.npy'),
                                          np.load(PARENT/f'i{iteration:05d}'/panel/'recall.f64.npy'))
            np.testing.assert_allclose(records[panel]['recall'], row['recall'][panel], atol=1e-14, rtol=0)
            np.testing.assert_allclose(records[panel]['continuity'], row['continuity'][panel], atol=1e-14, rtol=0)
        for name, control, control_records in [('direct300K', direct, direct_records),
                                               ('same_iterations_PCA', pca, pca_records)]:
            delta = values-control
            compared = row['comparisons'][name]
            np.testing.assert_allclose(delta.mean(axis=0), compared['difference'], atol=1e-14, rtol=0)
            minimum = min(float(np.min(np.asarray(records[p]['cohort_macro'][f])-control_records[p]['cohort_macro'][f]))
                          for p in BUDGETS for f in ['field', 'decade', 'type'])
            np.testing.assert_allclose(minimum, compared['minimum_cohort_macro_difference'], atol=1e-14, rtol=0)
            deltas.append(delta)
        audits.append({'iterations': iteration, 'full_training_median_spacing_recomputed': True,
            'scalar_placement_rows': witness_rows, 'candidate_witnesses': witnesses, 'PCA_control_witnesses': pca_witnesses})
    rebuilt = np.concatenate(deltas, axis=1)
    checked(STUDY/'paired-query-differences.f64.npy', result['paired_query_sha256'])
    checked(STUDY/'bootstrap-differences.f64.npy', result['bootstrap_sha256'])
    np.testing.assert_array_equal(rebuilt, np.load(STUDY/'paired-query-differences.f64.npy'))
    independent = explicit_bootstrap(rebuilt, 50000, plan['bootstrap_seed'], check)
    saved = np.load(STUDY/'bootstrap-differences.f64.npy')
    np.testing.assert_allclose(independent, saved, atol=2e-14, rtol=0)
    intervals = np.quantile(independent, [.025/54, 1-.025/54], axis=0).T
    for i, row in enumerate(result['candidates']):
        for j, name in enumerate(['direct300K', 'same_iterations_PCA']):
            np.testing.assert_allclose(intervals[18*i+9*j:18*i+9*j+9], row['comparisons'][name]['family95_intervals'], atol=2e-14, rtol=0)
        decisions = screen(row['comparisons']['direct300K'], row['comparisons']['same_iterations_PCA'])
        assert decisions == list(row['screen'].values()) and all(decisions) == row['screen_pass']
    check()
    write_json(output, {'status': 'passed', 'created_utc': now(),
        'summary_sha256': sha256(STUDY/'summary.json'), 'contract_sha256': sha256(STUDY/'contract.json'),
        'available_snapshots': available, 'all_registered_snapshots_available': available == [750, 1250, 2250],
        'snapshots': audits, 'direct_control_witnesses': direct_witnesses,
        'independent_bootstrap_replayed': True, 'max_bootstrap_floating_order_error': float(np.max(abs(independent-saved))),
        'screen_pass_count': sum(r['screen_pass'] for r in result['candidates']),
        'seconds': time.monotonic()-started, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'original_program_window_respected': True, 'worker_sha256': sha256(Path(__file__)),
        'scope': 'Artifact, placement, metric and decision audit; does not independently rerun the2M coordinate optimization.',
        'final_test_queries_used': False})


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except BaseException as exc:
        if not (STUDY/'result-audit-error.json').exists():
            write_json(STUDY/'result-audit-error.json', {'status': 'failed', 'error': repr(exc), 'utc': now()})
        raise
