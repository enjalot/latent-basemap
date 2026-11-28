"""Full2M restart qualification for two affinity targets, then fixed50/200 updates."""
import gc
import pickle
import signal
from scipy.sparse import csr_matrix
import openTSNE
from openTSNE import TSNE, affinity, OptimizationInterrupt
from threadpoolctl import threadpool_limits
from scale_common import *


def fresh(d, affinities, initial):
    model = TSNE(n_components=d, perplexity=100, initialization='pca', learning_rate='auto',
        initial_momentum=.8, final_momentum=.8, negative_gradient_method='fft' if d == 2 else 'bh',
        theta=.5, dof=1, max_step_norm=5, n_jobs=16, random_state=0, verbose=False)
    result = model.prepare_initial(affinities=affinities, initialization=initial)
    np.testing.assert_array_equal(np.asarray(result), initial)
    assert result.optimizer.gains is None and result.optimizer.update is None
    return result


def run():
    started = time.monotonic()
    plan, limits = qualify(), window()
    guard(limits['fit_deadline_timestamp'])
    assert openTSNE.__version__ == '1.0.4'
    out = STUDY / 'fits'
    out.mkdir(exist_ok=False)
    # Copy-on-write permits the Cython writable buffer interface without changing files.
    arrays, affinities, fingerprints = {}, {}, {}
    for case in SCALES:
        arrays[case] = {name: np.load(AFFINITY / case / filename, mmap_mode='c') for name, filename in
            [('data', 'data.f64.npy'), ('indices', 'indices.i32.npy'), ('indptr', 'indptr.i32.npy')]}
        matrix = csr_matrix((2000000, 2000000), dtype=np.float64)
        for name, value in arrays[case].items():
            setattr(matrix, name, value)
        affinities[case] = affinity.PrecomputedAffinities(matrix, normalize=False)
        assert affinities[case].P is matrix and matrix.nnz == plan['affinity_nnz'][case]
        fingerprints[case] = {name: array_sha(value) for name, value in arrays[case].items()}
    bindings, qualifications = {}, {}
    for case, d in CASES:
        key = case_key(case, d)
        guard(limits['fit_deadline_timestamp'])
        directory = out / key
        directory.mkdir()
        initial = np.load(paths(d)['initial'])
        binding = {'contract_sha256': sha256(STUDY / 'contract.json'),
            'affinity_complete_sha256': sha256(AFFINITY / 'complete.json'), 'affinity_fingerprints': fingerprints[case], 'case': case,
            'initialization_sha256': plan['input_sha256'][str(paths(d)['initial'])],
            'worker_sha256': sha256(Path(__file__)), 'openTSNE_version': openTSNE.__version__,
            'numpy_version': np.__version__, 'dimension': d, 'training_anchors': 2000000,
            'normal_phase_only': True, 'early_exaggeration_steps': 0, 'exaggeration': 1,
            'momentum': .8, 'learning_rate': 'auto', 'maximum_normal_updates': TARGET[d],
            'negative_gradient_method': 'fft' if d == 2 else 'bh', 'final_test_queries_used': False}
        bindings[key] = binding
        write_json(directory / 'contract.json', binding)
        qstart = time.monotonic()
        continuous, split = fresh(d, affinities[case], initial), fresh(d, affinities[case], initial)
        tick = time.monotonic()
        continuous.optimize(4, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
        reference_seconds = time.monotonic() - tick
        expected = capture(continuous, 4, binding)
        split.optimize(2, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
        middle = capture(split, 2, binding)
        save(directory / 'qualification-middle.pkl', middle)
        with (directory / 'qualification-middle.pkl').open('rb') as stream:
            loaded = pickle.load(stream)
        same(middle, loaded)
        split = restore(loaded, affinities[case], binding)
        split.optimize(2, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
        error = same(expected, capture(split, 4, binding), kl_atol=1e-10)
        same(middle, loaded)
        qualification = {'status': 'passed', 'dimension': d, 'case': case, 'completed_utc': now(),
            'full2M_continuous4_vs2_disk2_arrays_exact': True, 'caller_state_unchanged': True,
            'KL_absolute_difference': error, 'KL_tolerance': 1e-10, 'qualification_updates_discarded': True,
            'four_step_reference_seconds': reference_seconds,
            'target_forecast_with50percent_and120seconds': reference_seconds / 4 * TARGET[d] * 1.5 + 120,
            'seconds': time.monotonic() - qstart, 'binding': binding,
            'middle_sha256': sha256(directory / 'qualification-middle.pkl')}
        write_json(directory / 'full-restart-qualification.json', qualification)
        qualifications[key] = qualification
        del continuous, split, expected, middle, loaded, initial
        gc.collect()
    assert {case: {name: array_sha(value) for name, value in group.items()} for case, group in arrays.items()} == fingerprints
    forecast = sum(v['target_forecast_with50percent_and120seconds'] for v in qualifications.values())
    guard(limits['fit_deadline_timestamp'])
    assert time.time() + forecast < limits['fit_deadline_timestamp'], 'measured forecast exceeds fit window'
    write_json(STUDY / 'fit-admission.json', {'status': 'admitted_after_full2M_new_affinity_restart_and_timing',
        'utc': now(), 'contract_sha256': sha256(STUDY / 'contract.json'), 'qualification': qualifications,
        'forecast_seconds_with_margins': forecast, 'fit_deadline_timestamp': limits['fit_deadline_timestamp'],
        'affinity_memory_fingerprints_unchanged': True, 'fixed_targets': TARGET, 'no_adaptive_dose_selection': True})
    interrupted = False
    def stop(*unused):
        nonlocal interrupted
        interrupted = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    totals = {}
    for case, d in CASES:
        key = case_key(case, d)
        directory, binding = out / key, bindings[key]
        initial = np.load(paths(d)['initial'])
        embedding = fresh(d, affinities[case], initial)
        del initial
        completed, actual = 0, 0
        fit_start = time.monotonic()
        def callback(iteration, error, points):
            nonlocal actual, interrupted
            actual = completed + iteration - 1
            try:
                guard(limits['fit_deadline_timestamp'])
            except AssertionError:
                interrupted = True
            write_json(directory / 'progress.json', {'status': 'optimizing', 'utc': now(), 'pid': os.getpid(),
                'completed_block_updates': completed, 'actual_updates_at_callback': actual,
                'iteration_about_to_update': completed + iteration, 'KL': float(error),
                'fit_seconds': time.monotonic() - fit_start})
            return interrupted
        while completed < TARGET[d] and not interrupted:
            guard(limits['fit_deadline_timestamp'])
            count = min(50, TARGET[d] - completed)
            try:
                embedding.optimize(count, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True,
                    propagate_exception=True, callbacks=callback, callbacks_every_iters=5)
                completed += count
            except OptimizationInterrupt as error:
                embedding = error.final_embedding
                completed = actual
            payload = capture(embedding, completed, binding)
            save(directory / 'state.pkl', payload)
            write_json(directory / 'checkpoint-receipt.json', {'completed_updates': completed,
                'utc': now(), 'checkpoint_sha256': sha256(directory / 'state.pkl')})
        assert completed == TARGET[d] and not interrupted, 'fit interrupted; previous compact states retained'
        snapshot = directory / f'i{completed:05d}'
        snapshot.mkdir()
        os.link(directory / 'state.pkl', snapshot / 'state.pkl')
        np.save(snapshot / 'anchors.f64.npy', payload['coordinates'])
        receipt = {'status': 'complete', 'completed_utc': now(), 'binding': binding,
            'completed_updates': completed, 'checkpoint_sha256': sha256(snapshot / 'state.pkl'),
            'coordinate_sha256': sha256(snapshot / 'anchors.f64.npy'), 'fit_seconds': time.monotonic() - fit_start,
            'qualification_sha256': sha256(directory / 'full-restart-qualification.json'),
            'fit_admission_sha256': sha256(STUDY / 'fit-admission.json'), 'KL': float(embedding.kl_divergence),
            'final_test_queries_used': False}
        write_json(snapshot / 'complete.json', receipt)
        write_json(directory / 'terminal.json', {'status': 'complete', 'additional_updates': completed,
            'fit_seconds': receipt['fit_seconds'], 'completed_utc': now(), 'final_test_queries_used': False})
        totals[key] = receipt
        del embedding, payload
        gc.collect()
    assert {case: {name: array_sha(value) for name, value in group.items()} for case, group in arrays.items()} == fingerprints
    for case in SCALES:
        for filename in ['data.f64.npy', 'indices.i32.npy', 'indptr.i32.npy']:
            checked(AFFINITY / case / filename, plan['input_sha256'][str(AFFINITY / case / filename)])
    write_json(out / 'terminal.json', {'status': 'complete', 'completed_utc': now(), 'endpoints': totals,
        'affinity_memory_and_files_unchanged': True, 'seconds': time.monotonic() - started,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'final_test_queries_used': False})


if __name__ == '__main__':
    with threadpool_limits(limits=4, user_api='blas'):
        run()
