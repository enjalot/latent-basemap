"""Both-panel marginal dose scores with an independent state/bootstrap audit."""
from threadpoolctl import threadpool_limits
from dose_extension_common import *


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    plan = qualify(False); window = read(STUDY/'window.json')
    check = lambda: resource_check(window['deadline_timestamp'], rss_gib=4)
    assert read(STUDY/'gpu-terminal.json')['status'] == 'complete'
    if (STUDY/'summary.json').exists() or (STUDY/'result-audit.json').exists():
        raise FileExistsError('Preserve completed scores')
    _, rows = row_roles()
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], rows[2000000:])
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    values, records, score_paths, point_paths = {}, {}, {}, {}
    started = time.monotonic()
    for d in [2, 3]:
        check()
        current = STUDY/'maps'/f'{d}d-400k'; snapshot = branch(d)/'u0400000'
        receipt = read(current/'complete.json')
        checked(snapshot/'complete.json', receipt['fit_receipt_sha256'])
        checked(STUDY/'contract.json', receipt['study_contract_sha256'])
        checked(STUDY/'window.json', receipt['window_sha256'])
        checked(CODE/'project_dose_extension.py', receipt['worker_sha256'])
        checked(current/'coordinates.f32.npy', receipt['coordinates_sha256'])
        points = np.load(current/'coordinates.f32.npy', mmap_mode='r')
        np.testing.assert_array_equal(np.concatenate([points[:250000], points[2000000:]]),
                                      np.load(snapshot/'evaluation.f32.npy'))
        folder = STUDY/'scores'/f'{d}d-400k'; folder.mkdir(parents=True, exist_ok=False)
        binding = {'fit_receipt_sha256': sha256(snapshot/'complete.json'),
            'coordinate_sha256': receipt['coordinates_sha256'], 'dimension': d, 'updates': 400000,
            'extension_contract_sha256': sha256(STUDY/'contract.json')}
        values[f'{d}d-400k'], records[f'{d}d-400k'] = score(points, folder, binding, metadata, truths, check)
        write_json(folder/'complete.json', {'status': 'complete', 'binding': binding,
            'score_sha256': {panel: sha256(folder/panel/'score.json') for panel in BUDGETS},
            'final_test_queries_used': False})
        score_paths[f'{d}d-400k'], point_paths[f'{d}d-400k'] = folder, current/'coordinates.f32.npy'
        old_folder = C/f'native-local-cap-v1/control-{d}d'
        old_points = C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy'
        values[f'{d}d-300k'], records[f'{d}d-300k'], _ = verify_metrics(old_folder,
            np.load(old_points), metadata, truths, check)
        score_paths[f'{d}d-300k'], point_paths[f'{d}d-300k'] = old_folder, old_points
    delta = np.concatenate([values[f'{d}d-400k']-values[f'{d}d-300k'] for d in [2, 3]], axis=1)
    bootstrap = paired_bootstrap(delta, 50000, plan['bootstrap_seed'], check)
    intervals = np.quantile(bootstrap, [.025/18, 1-.025/18], axis=0).T
    np.save(STUDY/'paired-query-differences.f64.npy', delta)
    np.save(STUDY/'bootstrap-differences.f64.npy', bootstrap)
    comparisons = []
    for i, d in enumerate([2, 3]):
        mean = delta[:, 9*i:9*(i+1)].mean(axis=0); ci = intervals[9*i:9*(i+1)]
        worst = min(float(np.min(np.asarray(records[f'{d}d-400k'][p]['cohort_macro'][f])-
                                records[f'{d}d-300k'][p]['cohort_macro'][f]))
                    for p in BUDGETS for f in ['field', 'decade', 'type'])
        retention = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01
        practical = min(mean[[0, 4]]) >= .01 and min(ci[[0, 4], 0]) > 0
        comparisons.append({'dimension': d, 'difference': mean.tolist(), 'family95_intervals': ci.tolist(),
            'minimum_cohort_macro_difference': worst, 'retention_passed': bool(retention),
            'one_point_both_panel_tight_screen_passed': bool(retention and practical),
            'interpretation': 'Marginal dose diagnostic; screen outcome is not an automatic further-dose decision.'})
    write_json(STUDY/'summary.json', {'status': 'complete', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'comparisons': comparisons,
        'means': {key: val.mean(axis=0).tolist() for key, val in values.items()},
        'metrics': METRICS, 'family_size': 18, 'bootstrap_resamples': 50000,
        'bootstrap_seed': plan['bootstrap_seed'], 'bootstrap_sha256': sha256(STUDY/'bootstrap-differences.f64.npy'),
        'paired_query_sha256': sha256(STUDY/'paired-query-differences.f64.npy'),
        'seconds_before_audit': time.monotonic()-started, 'no_automatic_further_extension': True,
        'final_test_queries_used': False})
    # Independent coefficient calculation, explicit resampling and checkpoint checks.
    audits = {}; rebuilt = {}
    source = np.load(ROOT/'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    torch.set_num_threads(4)
    for d in [2, 3]:
        for dose in [300, 400]:
            key = f'{d}d-{dose}k'; points = np.load(point_paths[key])
            rebuilt[key], replayed, witnesses = verify_metrics(score_paths[key], points, metadata, truths, check)
            np.testing.assert_array_equal(rebuilt[key], values[key])
            snapshot = parent(d) if dose == 300 else branch(d)/'u0400000'
            state = audit_state(snapshot, points, rows, source)
            audits[key] = {'state': state, 'metric_witnesses': witnesses}
    stacked = np.stack([rebuilt[key] for key in ['2d-300k', '2d-400k', '3d-300k', '3d-400k']])
    coefficients = np.array([[-1, 1, 0, 0], [0, 0, -1, 1]])
    independent = np.einsum('ck,kqm->qcm', coefficients, stacked).reshape(5000, 18)
    np.testing.assert_array_equal(independent, delta)
    replay = explicit_bootstrap(independent, 50000, plan['bootstrap_seed'], check)
    np.testing.assert_allclose(replay, bootstrap, atol=5e-14, rtol=0)
    ci_replay = np.quantile(replay, [.025/18, 1-.025/18], axis=0).T
    for i, row in enumerate(comparisons):
        mean = independent[:, i*9:(i+1)*9].mean(axis=0); ci = ci_replay[i*9:(i+1)*9]
        np.testing.assert_allclose(ci, row['family95_intervals'], atol=5e-14, rtol=0)
        d = row['dimension']
        macro = min(min(a-b for a, b in zip(records[f'{d}d-400k'][p]['cohort_macro'][f],
                                             records[f'{d}d-300k'][p]['cohort_macro'][f]))
                    for p in BUDGETS for f in ['field', 'decade', 'type'])
        np.testing.assert_equal(macro, row['minimum_cohort_macro_difference'])
        keep = all(mean[j] >= -.005 for j in [1, 2, 3, 5, 6, 7, 8]) and macro >= -.01
        improve = all(mean[j] >= .01 and ci[j, 0] > 0 for j in [0, 4])
        assert row['retention_passed'] == keep
        assert row['one_point_both_panel_tight_screen_passed'] == (keep and improve)
    assert not torch.cuda.is_initialized()
    write_json(STUDY/'result-audit.json', {'status': 'passed', 'completed_utc': now(),
        'summary_sha256': sha256(STUDY/'summary.json'), 'endpoint_audits': audits,
        'all18_contrasts_intervals_and_screens_reproduced': True,
        'explicit_vs_frequency_bootstrap_max_abs': float(np.max(abs(replay-bootstrap))),
        'total_scoring_and_audit_seconds': time.monotonic()-started,
        'worker_sha256': sha256(Path(__file__)), 'final_test_queries_used': False})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
