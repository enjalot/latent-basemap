"""Independent final-state, placement, metric and paired-family checks."""
import argparse
import pickle
import re
from tsne_completion_common import *


def state_audit():
    started = time.monotonic(); plan = qualified(); decision = reviewed_parent(plan)
    fit = read(STUDY/'fit/complete.json'); qualification = read(STUDY/'parent-qualification.json')
    assert fit['status'] == 'complete' and fit['actual_completed_updates'] == 2250 and fit['reason'] is None
    checked(STUDY/'fit/state.pkl', fit['checkpoint_sha256'])
    checked(STUDY/'fit/anchors.f32.npy', fit['coordinate_sha256'])
    checked(STUDY/'parent-qualification.json', fit['qualification_sha256'])
    binding = read(STUDY/'fit/contract.json')
    assert all(fit[key] == value for key, value in binding.items())
    checked(STUDY/'contract.json', binding['contract_sha256'])
    checked(STUDY/'window.json', binding['window_sha256'])
    with (STUDY/'fit/state.pkl').open('rb') as stream:
        saved = pickle.load(stream)
    assert saved['binding'] == read(STUDY/'fit/contract.json')
    assert saved['actual_completed_updates'] == 2250
    assert saved['binding']['parent_actual_updates'] == qualification['accounting']['actual_completed_updates']
    assert fit['additional_actual_updates'] == 2250-saved['binding']['parent_actual_updates']
    embedding = saved['embedding']; assert embedding.shape == (2000000, 3)
    np.testing.assert_array_equal(np.asarray(embedding, dtype=np.float32), np.load(STUDY/'fit/anchors.f32.npy'))
    arrays = {'coordinates': np.asarray(embedding), 'gains': embedding.optimizer.gains,
        'update': embedding.optimizer.update, 'P_data': embedding.affinities.P.data,
        'P_indices': embedding.affinities.P.indices, 'P_indptr': embedding.affinities.P.indptr}
    for key, array in arrays.items():
        assert array_sha(array) == fit['final_fingerprints'][key]
        if key.startswith('P_'):
            assert array_sha(array) == qualification['source_fingerprints'][key]
        else:
            assert array.shape == (2000000, 3) and np.isfinite(array).all()
    assert embedding.gradient_descent_params == qualification['gradient_descent_params'] == fit['gradient_descent_params']
    lines = (STUDY/'fit.log').read_text().splitlines()
    requests = [int(match[1]) for line in lines if (match := re.fullmatch(
        r'===> Running optimization with exaggeration=1\.00, lr=2000000\.00 for ([0-9]+) iterations\.\.\.', line))]
    completed50 = sum(bool(re.fullmatch(r'Iteration\s+50, KL divergence\s+\S+, 50 iterations in [0-9.]+ sec', line)) for line in lines)
    assert requests and all(steps == 50 for steps in requests[:-1]) and 1 <= requests[-1] <= 50
    assert sum(requests) == fit['additional_actual_updates']
    assert completed50 == sum(steps == 50 for steps in requests)
    assert sum(line.startswith('   --> Time elapsed:') for line in lines) == len(requests)
    checked(PARENT/'state.pkl', qualification['parent_state_sha256'])
    write_json(STUDY/'state-audit.json', {'status': 'passed', 'completed_utc': now(),
        'fit_receipt_sha256': sha256(STUDY/'fit/complete.json'), 'qualification_sha256': sha256(STUDY/'parent-qualification.json'),
        'checkpoint_and_export_match': True, 'optimizer_and_affinity_fingerprints_match': True,
        'parent_checkpoint_unchanged': True, 'additional_requested_updates': sum(requests),
        'completed50_blocks': completed50, 'normal_return_count': len(requests),
        'actual_completed_updates': 2250, 'seconds': time.monotonic()-started,
        'worker_sha256': sha256(Path(__file__)), 'final_test_queries_used': False})


def metrics_audit(check, metadata, truths):
    from scipy.spatial import cKDTree
    from campaign_native_local_cap import BUDGETS
    from audit_native_init_result import verify_metrics, scalar_placement, explicit_bootstrap
    started = time.monotonic(); summary = read(STUDY/'summary.json')
    checked(STUDY/'contract.json', summary['contract_sha256'])
    checked(STUDY/'state-audit.json', summary['state_audit_sha256'])
    checked(STUDY/'bootstrap-differences.f64.npy', summary['bootstrap_sha256'])
    checked(STUDY/'paired-query-differences.f64.npy', summary['paired_query_differences_sha256'])
    receipt = read(STUDY/'placed/complete.json')
    checked(STUDY/'fit/complete.json', receipt['fit_receipt_sha256'])
    checked(STUDY/'placed/coordinates.f32.npy', receipt['coordinate_sha256'])
    checked(BASELINE/'placement-search/complete.json', receipt['search_receipt_sha256'])
    anchors = np.load(STUDY/'fit/anchors.f32.npy')
    points = np.load(STUDY/'placed/coordinates.f32.npy')
    assert points.shape == (2005000, 3) and np.isfinite(points).all()
    positions = anchors.astype(np.float64)
    spacing = cKDTree(positions).query(positions, k=2, workers=4)[0][:, 1]
    np.testing.assert_equal(2*float(np.median(spacing)), receipt['bandwidth'])
    nearest = np.load(BASELINE/'placement-search/nearest.u32.npy', mmap_mode='r')
    similarity = np.load(BASELINE/'placement-search/cosine.f32.npy', mmap_mode='r')
    rows = [0, 1, 271, 250000, 1999999, 2000000, 2004999]
    for row in rows:
        check(stage='scalar_placement_witness', row=row)
        np.testing.assert_allclose(points[row], scalar_placement(similarity[row], nearest[row], anchors,
                                   receipt['bandwidth']), atol=1e-7, rtol=1e-7)
    values, records, witnesses = {}, {}, {}
    for key, coordinate in {'completed2250': STUDY/'placed/coordinates.f32.npy', **control_coordinates()}.items():
        folder = STUDY/'scores'/key; complete = read(folder/'complete.json')
        checked(coordinate, complete['binding']['coordinate_sha256'])
        values[key], records[key], witnesses[key] = verify_metrics(folder, np.load(coordinate), metadata, truths, check)
        np.testing.assert_allclose(values[key].mean(axis=0), summary['means'][key], atol=1e-14, rtol=0)
        for panel in BUDGETS:
            checked(folder/panel/'score.json', complete['scores'][panel])
            assert records[key][panel]['binding'] == complete['binding']
    cells = np.stack([values[key] for key in ['completed2250', *CONTROLS]])
    matrix = np.array([[1, -1, 0, 0], [1, 0, -1, 0], [1, 0, 0, -1]])
    delta = np.einsum('ck,kqm->qcm', matrix, cells).reshape(5000, FAMILY)
    np.testing.assert_allclose(delta, np.load(STUDY/'paired-query-differences.f64.npy'), atol=4e-16, rtol=0)
    replay = explicit_bootstrap(delta, DRAWS, SEED, check)
    production = np.load(STUDY/'bootstrap-differences.f64.npy')
    np.testing.assert_allclose(replay, production, atol=5e-14, rtol=0)
    intervals = np.quantile(replay, [.025/FAMILY, 1-.025/FAMILY], axis=0).T
    for i, row in enumerate(summary['comparisons']):
        assert row['control'] == CONTROLS[i]
        mean = delta[:, i*9:(i+1)*9].mean(axis=0); ci = intervals[i*9:(i+1)*9]
        np.testing.assert_allclose(mean, row['difference'], atol=1e-14, rtol=0)
        np.testing.assert_allclose(ci, row['family95_intervals'], atol=5e-14, rtol=0)
        candidate, control = records['completed2250'], records[row['control']]
        minimum = min(float(np.min(np.asarray(candidate[p]['cohort_macro'][f])-np.asarray(control[p]['cohort_macro'][f])))
                      for p in BUDGETS for f in ['field', 'decade', 'type'])
        np.testing.assert_equal(minimum, row['minimum_cohort_macro_difference'])
        if row['control'] == 'previous1250':
            assert 'screen' not in row
        else:
            screen = {'both_tight_gain_ge_1pp_and_family_lower_gt0': bool(mean[0] >= .01 and mean[4] >= .01 and ci[0, 0] > 0 and ci[4, 0] > 0),
                'wider_and_continuity_retained': bool(all(mean[j] >= -.005 for j in [1, 2, 3, 5, 6, 7, 8])),
                'all_cohort_macros_retained': bool(minimum >= -.01)}
            assert screen == row['screen'] and all(screen.values()) == row['screen_passed']
    write_json(STUDY/'result-audit.json', {'status': 'passed', 'completed_utc': now(),
        'summary_sha256': sha256(STUDY/'summary.json'), 'state_audit_sha256': sha256(STUDY/'state-audit.json'),
        'all27_contrasts_intervals_and_screens_reproduced': True,
        'full_anchor_bandwidth_replayed': True, 'scalar_placement_witness_rows': rows,
        'metric_witnesses': witnesses, 'explicit_bootstrap_max_abs_error': float(np.max(abs(replay-production))),
        'seconds': time.monotonic()-started, 'worker_sha256': sha256(Path(__file__)), 'final_test_queries_used': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--state', action='store_true', required=True)
    parser.parse_args(); state_audit()
