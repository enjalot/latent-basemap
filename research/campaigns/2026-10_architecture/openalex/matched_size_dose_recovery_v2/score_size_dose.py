"""CPU score and independent audit of all matched-size dose checkpoints."""
import sys
import time
import torch
from threadpoolctl import threadpool_limits
from size_dose_common import *
from size_dose_contrasts import specifications, differences, compare
for folder in [C/'native-local-cap-code-v1', C/'native-init-tsne-code-v2', C/'native-init-tsne-audit-code-v1']:
    sys.path.insert(0, str(folder))
from campaign_native_local_cap import score, BUDGETS
from local_cap_geometry import paired_bootstrap
from audit_native_init_result import verify_metrics, explicit_bootstrap
from campaign_density_score import truth_arrays
from train import normalized
import native


def audit_state(size, d, dose, points, rows, source):
    fit, path = endpoint_paths(size, d, dose)
    receipt = read(fit/'complete.json')
    old = size == 12 and dose == 90000
    for name in ['checkpoint.pt', 'model.pt']:
        checked(fit/name, receipt['files'][name]['sha256'] if old else receipt['files'][name])
    saved = torch.load(fit/'checkpoint.pt', map_location='cpu', weights_only=False)
    exported = torch.load(fit/'model.pt', map_location='cpu', weights_only=False)
    binding = read((fit if old else fit.parent)/'contract.json')
    assert saved['binding'] == exported['binding'] == binding
    for field, value in binding.items():
        assert receipt[field] == value
    count = 'successful_updates' if old else 'completed_total'
    assert saved[count] == exported[count] == receipt[count] == dose
    steps = sorted(set(float(s['step']) for s in saved['optimizer']['state'].values()))
    assert steps == [float(dose)]
    assert saved['model'].keys() == exported['model'].keys()
    for name, value in saved['model'].items():
        assert torch.equal(value, exported['model'][name]) and torch.isfinite(value).all()
    for state in saved['optimizer']['state'].values():
        assert all(torch.isfinite(v).all() for v in state.values() if isinstance(v, torch.Tensor))
    assert saved['scaler']['scale'] > 0
    assert all(name in saved for name in ['generator', 'cpu_rng', 'cuda_rng', 'overflow_retries'])
    group, = saved['optimizer']['param_groups']
    assert group['lr'] == .0003 and group['weight_decay'] == .01
    net = native.make_model(d, device='cpu').eval(); net.load_state_dict(exported['model'])
    witness = np.array([0, 271, 249999, 250000, 1000000, 1999999, 2000000, 2004999])
    with torch.inference_mode():
        expected = net(torch.from_numpy(normalized(source[rows[witness]]).astype(np.float32))).numpy()
    np.testing.assert_allclose(points[witness], expected, atol=1e-5, rtol=1e-5)
    return {'completed_total': dose, 'optimizer_steps': steps, 'export_matches_checkpoint': True,
        'model_and_optimizer_finite': True, 'RNG_and_scaler_present': True,
        'inference_rows': witness.tolist(), 'maximum_CPU_GPU_absolute_difference': float(np.max(abs(expected-points[witness])))}


def verify_endpoint(size, d, dose, plan):
    fit, path = endpoint_paths(size, d, dose)
    if size == 12 and dose != 90000:
        receipt = read(fit/'complete.json')
        endpoint_study=STUDY if (d,dose)==(3,300000) else ORIGINAL
        endpoint_code=CODE if (d,dose)==(3,300000) else C/'matched-size-dose-code-v1'
        checked(endpoint_study/'contract.json', receipt['study_contract_sha256'])
        checked(endpoint_study/'window.json', receipt['window_sha256'])
        checked(endpoint_code/'train_size_dose.py', receipt['worker_sha256'])
        for name, digest in receipt['files'].items():
            checked(fit/name, digest)
    elif size == 2 and dose != 300000:
        receipt = read(path.parent/'complete.json')
        checked(ORIGINAL/'contract.json', receipt['contract_sha256'])
        checked(ORIGINAL/'window.json', receipt['window_sha256'])
        checked(fit/'complete.json', receipt['fit_receipt_sha256'])
        checked(path, receipt['coordinate_sha256'])
    else:
        checked(path, plan['input_sha256'][str(path)])
    points = np.load(path)
    assert points.shape == (2005000, d) and np.isfinite(points).all()
    if not (size == 12 and dose == 90000):
        # Never load the old 12M 260K projection containing the sealed final tail.
        old = np.load(fit/'evaluation.f32.npy')
        assert old.shape == (255000, d)
        np.testing.assert_array_equal(np.concatenate([points[:250000], points[2000000:]]), old)
    return points


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    started = time.monotonic(); plan = qualify(False); window = admitted(True)
    assert read(STUDY/'gpu-terminal.json')['status'] == 'complete'
    check = lambda: guard(window['deadline_timestamp'], 6)
    qualify(True, window['deadline_timestamp'])
    if any((STUDY/name).exists() for name in ['summary.json', 'result-audit.json']):
        raise FileExistsError('Preserve scoring attempt')
    _, rows = row_roles(); metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], rows[2000000:])
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    values, records, inputs = {}, {}, {}
    for size, d, dose in endpoint_keys():
        check(); name = key(size, d, dose)
        fit, path = endpoint_paths(size, d, dose); points = verify_endpoint(size, d, dose, plan)
        folder = STUDY/'scores'/name; folder.mkdir(parents=True, exist_ok=False)
        binding = {'contract_sha256': sha256(STUDY/'contract.json'), 'fit_receipt_sha256': sha256(fit/'complete.json'),
            'coordinate_sha256': sha256(path), 'size': size, 'dimension': d, 'updates': dose}
        values[name], records[name] = score(points, folder, binding, metadata, truths, check)
        write_json(folder/'complete.json', {'status': 'complete', 'binding': binding,
            'score_sha256': {p: sha256(folder/p/'score.json') for p in BUDGETS}, 'final_test_queries_used': False})
        inputs[str(folder/'complete.json')] = sha256(folder/'complete.json')
        inputs[str(path)] = sha256(path)
        write_json(STUDY/'score-progress.json', {'status': 'scoring', 'complete_endpoints': list(values), 'updated_utc': now()})
    delta = differences(values)
    assert delta.shape == (5000, 90)
    boot = paired_bootstrap(delta, plan['bootstrap_resamples'], plan['bootstrap_seed'], check)
    intervals = np.quantile(boot, [.025/90, 1-.025/90], axis=0).T
    comparisons = compare(delta, intervals, records)
    np.save(STUDY/'paired-query-differences.f64.npy', delta)
    np.save(STUDY/'bootstrap-differences.f64.npy', boot)
    summary = {'status': 'complete', 'completed_utc': now(), 'contract_sha256': sha256(STUDY/'contract.json'),
        'metrics': METRICS, 'comparisons': comparisons, 'means': {k: v.mean(axis=0).tolist() for k, v in values.items()},
        'family_size': 90, 'bootstrap_resamples': plan['bootstrap_resamples'], 'bootstrap_seed': plan['bootstrap_seed'],
        'input_sha256': inputs, 'paired_query_sha256': sha256(STUDY/'paired-query-differences.f64.npy'),
        'bootstrap_sha256': sha256(STUDY/'bootstrap-differences.f64.npy'),
        'interpretation': plan['interpretation'], 'seconds_before_audit': time.monotonic()-started,
        'no_automatic_promotion_or_further_extension': True, 'final_test_queries_used': False}
    write_json(STUDY/'summary.json', summary)
    # Reconstruct persisted metrics and all checkpoint states; use an independent
    # coefficient matrix and explicit query indexing for the resampling audit.
    rebuilt, audits, audited_records = {}, {}, {}
    source = np.load(SOURCE, mmap_mode='r'); torch.set_num_threads(4)
    for size, d, dose in endpoint_keys():
        check(); name = key(size, d, dose)
        points = verify_endpoint(size, d, dose, plan)
        folder = STUDY/'scores'/name
        checked(folder/'complete.json', inputs[str(folder/'complete.json')])
        rebuilt[name], audited_records[name], witnesses = verify_metrics(folder, points, metadata, truths, check)
        np.testing.assert_array_equal(rebuilt[name], values[name])
        audits[name] = {'state': audit_state(size, d, dose, points, rows, source), 'metric_witnesses': witnesses}
    names = [key(*parts) for parts in endpoint_keys()]
    coefficients = np.zeros((10, 14), dtype=np.int64)
    # Separate positional construction from the production terms dictionary.
    row = 0
    for d in [2, 3]:
        for dose in DOSES:
            coefficients[row, names.index(key(12, d, dose))] = 1
            coefficients[row, names.index(key(2, d, dose))] = -1
            row += 1
    for d in [2, 3]:
        coefficients[row, names.index(key(12, d, 300000))] = 1
        coefficients[row, names.index(key(12, d, 90000))] = -1
        row += 1
    for d in [2, 3]:
        for size, dose, sign in [(12, 300000, 1), (2, 300000, -1), (12, 100000, -1), (2, 100000, 1)]:
            coefficients[row, names.index(key(size, d, dose))] = sign
        row += 1
    independent = np.einsum('ck,kqm->qcm', coefficients, np.stack([rebuilt[name] for name in names])).reshape(5000, 90)
    np.testing.assert_allclose(independent, delta, atol=1e-15, rtol=0)
    replay = explicit_bootstrap(independent, plan['bootstrap_resamples'], plan['bootstrap_seed'], check)
    np.testing.assert_allclose(replay, boot, atol=5e-14, rtol=0)
    replay_ci = np.quantile(replay, [.025/90, 1-.025/90], axis=0).T
    np.testing.assert_allclose(replay_ci, intervals, atol=5e-14, rtol=0)
    for i, result in enumerate(comparisons):
        mean = independent[:, 9*i:9*(i+1)].mean(axis=0)
        np.testing.assert_allclose(mean, result['difference'], atol=5e-14, rtol=0)
        if result['primary_final_screen']:
            d = result['dimension']; left = audited_records[key(12, d, 300000)]; right = audited_records[key(2, d, 300000)]
            worst = min(float(np.min(np.array(left[p][kind][f])-right[p][kind][f]))
                        for p in BUDGETS for kind in ['cohort_macro', 'continuity_cohort_macro']
                        for f in ['field', 'decade', 'type'])
            retained = all(mean[j] >= -.005 for j in [1, 2, 3, 5, 6, 7, 8]) and worst >= -.01
            improved = all(mean[j] >= .01 and replay_ci[9*i+j, 0] > 0 for j in [0, 4])
            assert retained == result['retention_passed']
            assert (retained and improved) == result['one_point_both_panel_tight_screen_passed']
            np.testing.assert_allclose(worst, result['minimum_cohort_macro_difference'], atol=1e-14, rtol=0)
    assert not torch.cuda.is_initialized()
    write_json(STUDY/'result-audit.json', {'status': 'passed', 'completed_utc': now(),
        'summary_sha256': sha256(STUDY/'summary.json'), 'endpoint_audits': audits,
        'all90_contrasts_and_family_intervals_reproduced': True,
        'both_primary_screens_independently_reproduced': True,
        'explicit_vs_frequency_bootstrap_max_abs': float(np.max(abs(replay-boot))),
        'worker_sha256': sha256(Path(__file__)), 'total_seconds': time.monotonic()-started,
        'final_test_queries_used': False})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
