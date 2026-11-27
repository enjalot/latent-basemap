"""Evaluate anchor-movement interpolation and independently audit its results."""
import pickle
from threadpoolctl import threadpool_limits
from refinement_3d_score_common import *
from refinement_transport import transport
from qualify_refinement_transport import scalar
from campaign_native_local_cap import score, BUDGETS
from local_cap_geometry import paired_bootstrap
from audit_native_init_result import verify_metrics, explicit_bootstrap
from campaign_density_score import truth_arrays


def macro_difference(left, right):
    return min(float(np.min(np.asarray(left[p][kind][field])-right[p][kind][field]))
               for p in BUDGETS for kind in ['cohort_macro', 'continuity_cohort_macro']
               for field in ['field', 'decade', 'type'])


def load_snapshot(iteration, binding, check):
    folder = SOURCE/f'fit/i{iteration:05d}'; receipt = read(folder/'complete.json')
    assert receipt['status'] == 'complete' and receipt['completed_updates'] == iteration
    assert receipt['binding'] == binding
    checked(folder/'state.pkl', receipt['checkpoint_sha256'])
    checked(folder/'anchors.f64.npy', receipt['coordinate_sha256'])
    checked(SOURCE/'full-restart-qualification.json', receipt['qualification_sha256'])
    with (folder/'state.pkl').open('rb') as f:
        saved = pickle.load(f)
    assert saved['binding'] == binding and saved['completed_updates'] == iteration
    assert saved['schema'] == 'external-affinity-full-tsne-v1'
    points = np.load(folder/'anchors.f64.npy')
    assert points.shape == (2000000, 3) and points.dtype == np.float64 and np.isfinite(points).all()
    np.testing.assert_array_equal(saved['coordinates'], points)
    assert set(saved['optimizer']) == {'gains', 'update'}
    for array in saved['optimizer'].values():
        assert array.shape == points.shape and array.dtype == np.float64 and np.isfinite(array).all()
    params = saved['gradient_descent_params']
    assert params['dof'] == 1 and params['negative_gradient_method'] == 'bh'
    assert params['n_jobs'] == 16 and params['max_step_norm'] == 5
    assert saved['random_state'] == 0 and np.isfinite(saved['kl_divergence'])
    check()
    return points, {'status': 'passed', 'updates': iteration, 'coordinates_match_compact_state': True,
        'finite_gains_update_coordinates': True, 'checkpoint_sha256': receipt['checkpoint_sha256']}


def run():
    started = time.monotonic(); plan = qualify(); w = window()
    check = lambda: guard(w['deadline_timestamp'], 8)
    assert read(SOURCE/'fit/terminal.json')['status'] == 'complete'
    qualification = read(SOURCE/'full-restart-qualification.json')
    assert qualification['status'] == 'passed' and qualification['qualification_updates_discarded']
    if any((STUDY/name).exists() for name in ['scores', 'summary.json', 'result-audit.json']):
        raise FileExistsError('Preserve previous score attempt')
    binding = read(SOURCE/'fit/contract.json')
    checked(SOURCE/'contract.json', binding['contract_sha256']); checked(SOURCE/'window.json', binding['window_sha256'])
    checked(SOURCECODE/'fit_refinement_3d.py', binding['worker_sha256'])
    assert binding['affinity_fingerprints'] == qualification['binding']['affinity_fingerprints']
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([row['store_row'] for row in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([row['row'] for row in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    direct = np.load(DIRECT); initial = np.load(SOURCE/'initialization.f64.npy')
    nearest = np.load(SEARCH/'nearest.u32.npy', mmap_mode='r')
    similarity = np.load(SEARCH/'cosine.f32.npy', mmap_mode='r')
    radius = np.load(RADIUS)
    values, records, witnesses = {}, {}, {}
    values['direct'], records['direct'], witnesses['direct'] = verify_metrics(
        C/'native-local-cap-v1/control-3d', direct, metadata, truths, check)
    values['best'], records['best'], witnesses['best'] = verify_metrics(
        BEST, np.load(BEST/'coordinates.f32.npy'), metadata, truths, check)
    state_audits = {}
    for iteration in MILESTONES:
        refined, state_audits[str(iteration)] = load_snapshot(iteration, binding, check)
        moves = (refined-initial)/plan['scale']
        for capped in [False, True]:
            check(); name = case_name(iteration, capped)
            folder = STUDY/'maps'/name; folder.mkdir(parents=True, exist_ok=False)
            points = np.lib.format.open_memmap(folder/'coordinates.f32.npy', mode='w+', dtype=np.float32, shape=direct.shape)
            cap = 2. if capped else None
            clipped = 0; summed_fraction = 0.
            for begin in range(0, len(points), 16384):
                check(); end = min(begin+16384, len(points))
                points[begin:end], fractions = transport(direct[begin:end], moves,
                    nearest[begin:end], similarity[begin:end], radius[begin:end], cap)
                clipped += int(np.sum(fractions < 1)); summed_fraction += float(fractions.sum())
            points.flush()
            map_receipt = {'status': 'complete', 'iteration': iteration, 'capped': capped,
                'contract_sha256': sha256(STUDY/'contract.json'),
                'snapshot_receipt_sha256': sha256(SOURCE/f'fit/i{iteration:05d}/complete.json'),
                'coordinate_sha256': sha256(folder/'coordinates.f32.npy'),
                'clipped_rows': clipped, 'mean_fraction': summed_fraction/len(points),
                'final_test_queries_used': False}
            write_json(folder/'complete.json', map_receipt)
            output = STUDY/'scores'/name; output.mkdir(parents=True, exist_ok=False)
            values[name], records[name] = score(points, output,
                {'map_receipt_sha256': sha256(folder/'complete.json'), 'coordinate_sha256': map_receipt['coordinate_sha256']},
                metadata, truths, check)
            write_json(output/'complete.json', {'status': 'complete', 'coordinate_sha256': map_receipt['coordinate_sha256'],
                'score_sha256': {p: sha256(output/p/'score.json') for p in BUDGETS}, 'final_test_queries_used': False})
            write_json(STUDY/'score-progress.json', {'status': 'scoring', 'complete_cases': list(values), 'updated_utc': now()})
        del refined, moves
    names = [case_name(*case) for case in cases()]
    controls = ['direct', 'best']
    delta = np.concatenate([values[n]-values[c] for n in names for c in controls]+[
        values[case_name(i, True)]-values[case_name(i, False)] for i in MILESTONES], axis=1)
    assert delta.shape == (5000, 135)
    bootstrap = paired_bootstrap(delta, plan['bootstrap_resamples'], plan['bootstrap_seed'], check)
    ci = np.quantile(bootstrap, [.025/135, 1-.025/135], axis=0).T
    comparisons = []
    for j, name in enumerate(names):
        candidate = {'name': name, 'controls': {}}
        for k, control in enumerate(controls):
            offset = 9*(2*j+k)
            mean = delta[:, offset:offset+9].mean(axis=0)
            worst = macro_difference(records[name], records[control])
            keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01
            better = min(mean[[0, 4]]) >= .01 and min(ci[offset+np.array([0, 4]), 0]) > 0
            candidate['controls'][control] = {'difference': mean.tolist(),
                'family95_intervals': ci[offset:offset+9].tolist(),
                'minimum_cohort_macro_difference': worst, 'retention_passed': bool(keep),
                'one_point_both_panel_tight_screen_passed': bool(keep and better)}
        candidate['passes_both_control_screens'] = all(
            row['one_point_both_panel_tight_screen_passed'] for row in candidate['controls'].values())
        comparisons.append(candidate)
    interactions = [{'iteration': iteration, 'difference': delta[:, 108+9*j:117+9*j].mean(axis=0).tolist(),
        'family95_intervals': ci[108+9*j:117+9*j].tolist(), 'scope': 'Capped minus uncapped; descriptive.'}
        for j, iteration in enumerate(MILESTONES)]
    np.save(STUDY/'paired-query-differences.f64.npy', delta)
    np.save(STUDY/'bootstrap-differences.f64.npy', bootstrap)
    write_json(STUDY/'summary.json', {'status': 'complete', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'family_size': 135, 'metrics': METRICS,
        'bootstrap_resamples': plan['bootstrap_resamples'], 'bootstrap_seed': plan['bootstrap_seed'],
        'means': {n: v.mean(axis=0).tolist() for n, v in values.items()}, 'candidates': comparisons,
        'cap_differences': interactions, 'paired_query_sha256': sha256(STUDY/'paired-query-differences.f64.npy'),
        'bootstrap_sha256': sha256(STUDY/'bootstrap-differences.f64.npy'), 'seconds_before_audit': time.monotonic()-started,
        'no_automatic_promotion_or_further_extension': True, 'final_test_queries_used': False})
    # Independent scalar movement witnesses, complete metric witnesses, and a
    # coefficient-matrix/bootstrap replay use persisted coordinates and scores.
    rebuilt = {k: values[k] for k in controls}; audits = {}; audited_records = {k: records[k] for k in controls}
    witness_rows = np.array([0, 1, 271, 249999, 250000, 1000000, 1999999, 2000000, 2000271, 2004999])
    for iteration in MILESTONES:
        refined, state_audit = load_snapshot(iteration, binding, check)
        moves = (refined-initial)/plan['scale']
        for capped in [False, True]:
            name = case_name(iteration, capped); folder = STUDY/'maps'/name
            receipt = read(folder/'complete.json'); checked(folder/'coordinates.f32.npy', receipt['coordinate_sha256'])
            points = np.load(folder/'coordinates.f32.npy')
            expected = scalar(direct[witness_rows], moves, nearest[witness_rows], similarity[witness_rows],
                              radius[witness_rows], 2. if capped else None)
            np.testing.assert_allclose(points[witness_rows], expected, atol=2e-6, rtol=1e-6)
            if capped:
                lengths = np.linalg.norm(points.astype(np.float64)-direct, axis=1)
                tolerance = 2*np.finfo(np.float32).eps*np.maximum(1, np.linalg.norm(direct.astype(np.float64), axis=1))
                assert np.all(lengths <= 2*radius+tolerance)
            rebuilt[name], replayed, metric_witnesses = verify_metrics(STUDY/'scores'/name, points, metadata, truths, check)
            audited_records[name] = replayed
            np.testing.assert_array_equal(rebuilt[name], values[name])
            audits[name] = {'state': state_audit, 'scalar_witness_rows': witness_rows.tolist(),
                'scalar_max_abs_error': float(np.max(abs(points[witness_rows]-expected))), 'metric_witnesses': metric_witnesses,
                'all_cap_radii_respected': True if capped else None}
    order = [*controls, *names]; coefficients = np.zeros((15, 8), dtype=np.int64)
    for j in range(6):
        for k in range(2):
            coefficients[2*j+k, k] = -1; coefficients[2*j+k, j+2] = 1
    for j in range(3):
        coefficients[12+j, 2*j+2] = -1; coefficients[12+j, 2*j+3] = 1
    independent = np.einsum('ck,kqm->qcm', coefficients, np.stack([rebuilt[n] for n in order])).reshape(5000, 135)
    np.testing.assert_array_equal(independent, delta)
    replay = explicit_bootstrap(independent, plan['bootstrap_resamples'], plan['bootstrap_seed'], check)
    np.testing.assert_allclose(replay, bootstrap, atol=5e-14, rtol=0)
    replay_ci = np.quantile(replay, [.025/135, 1-.025/135], axis=0).T
    np.testing.assert_allclose(replay_ci, ci, atol=5e-14, rtol=0)
    for j, candidate in enumerate(comparisons):
        flags = []
        for k, control in enumerate(controls):
            offset = 9*(2*j+k); row = candidate['controls'][control]
            mean = independent[:, offset:offset+9].mean(axis=0)
            left, right = audited_records[candidate['name']], audited_records[control]
            worst = min(float(np.min(np.asarray(left[p][kind][field])-right[p][kind][field]))
                        for p in BUDGETS for kind in ['cohort_macro', 'continuity_cohort_macro']
                        for field in ['field', 'decade', 'type'])
            np.testing.assert_allclose(worst, row['minimum_cohort_macro_difference'], atol=1e-14, rtol=0)
            keep = all(mean[m] >= -.005 for m in [1, 2, 3, 5, 6, 7, 8]) and worst >= -.01
            gain = all(mean[m] >= .01 and replay_ci[offset+m, 0] > 0 for m in [0, 4])
            assert row['retention_passed'] == keep and row['one_point_both_panel_tight_screen_passed'] == (keep and gain)
            flags.append(bool(keep and gain))
        assert candidate['passes_both_control_screens'] == all(flags)
    write_json(STUDY/'result-audit.json', {'status': 'passed', 'completed_utc': now(),
        'summary_sha256': sha256(STUDY/'summary.json'), 'candidate_audits': audits,
        'all135_contrasts_intervals_and12_control_screens_reproduced': True,
        'explicit_vs_frequency_bootstrap_max_abs': float(np.max(abs(replay-bootstrap))),
        'total_seconds': time.monotonic()-started, 'worker_sha256': sha256(Path(__file__)), 'final_test_queries_used': False})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
