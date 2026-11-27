"""Full4M restart qualification, timing admission, then fixed50/200 normal updates."""
import gc
import pickle
import signal
from scipy.sparse import csr_matrix
import openTSNE
from openTSNE import TSNE, affinity, OptimizationInterrupt
from threadpoolctl import threadpool_limits
from support_common import *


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
    arrays = {name: np.load(AFFINITY / filename, mmap_mode='c') for name, filename in
        [('data', 'data.f64.npy'), ('indices', 'indices.i64.npy'), ('indptr', 'indptr.i64.npy')]}
    matrix = csr_matrix((4000000, 4000000), dtype=np.float64)
    for name, value in arrays.items():
        setattr(matrix, name, value)
    affinities = affinity.PrecomputedAffinities(matrix, normalize=False)
    assert affinities.P is matrix and matrix.nnz == plan['affinity_nnz']
    fingerprints = {name: array_sha(value) for name, value in arrays.items()}
    bindings, qualifications = {}, {}
    for d in [2, 3]:
        guard(limits['fit_deadline_timestamp'])
        directory = out / f'{d}d'
        directory.mkdir()
        initial = np.load(paths(d)['initial'])
        binding = {'contract_sha256': sha256(STUDY / 'contract.json'),
            'affinity_complete_sha256': sha256(AFFINITY / 'complete.json'), 'affinity_fingerprints': fingerprints,
            'initialization_sha256': plan['input_sha256'][str(paths(d)['initial'])],
            'worker_sha256': sha256(Path(__file__)), 'openTSNE_version': openTSNE.__version__,
            'numpy_version': np.__version__, 'dimension': d, 'training_anchors': 4000000,
            'normal_phase_only': True, 'early_exaggeration_steps': 0, 'exaggeration': 1,
            'momentum': .8, 'learning_rate': 'auto', 'maximum_normal_updates': TARGET[d],
            'negative_gradient_method': 'fft' if d == 2 else 'bh', 'final_test_queries_used': False}
        bindings[d] = binding
        write_json(directory / 'contract.json', binding)
        qstart = time.monotonic()
        prior = C / 'support4m-refinement-v1' / 'fits' / f'{d}d'
        source_receipt = prior / 'full-restart-qualification.json'
        source_state = prior / 'qualification-middle.pkl'
        checked(source_receipt, plan['input_sha256'][str(source_receipt)])
        checked(source_state, plan['input_sha256'][str(source_state)])
        inherited = read(source_receipt)
        assert inherited['status'] == 'passed' and inherited['full4M_continuous4_vs2_disk2_arrays_exact']
        assert inherited['binding']['affinity_fingerprints'] == fingerprints
        assert inherited['binding']['initialization_sha256'] == binding['initialization_sha256']
        assert inherited['binding']['affinity_complete_sha256'] == binding['affinity_complete_sha256']
        assert inherited['binding']['worker_sha256'] == plan['inherited_fit_worker_sha256']
        assert inherited['binding']['contract_sha256'] == plan['predecessor_contract_sha256']
        with source_state.open('rb') as stream:
            loaded = pickle.load(stream)
        assert loaded['binding'] == inherited['binding'] and loaded['completed_updates'] == 2
        template = fresh(d, affinities, initial)
        assert template.gradient_descent_params == loaded['gradient_descent_params']
        assert template.random_state == loaded['random_state'] == 0
        # Factory and production loops are byte-identical to the qualified worker.
        # Inputs are rehashed; no already-passed optimization test is rerun.
        os.link(source_state, directory / 'qualification-middle.pkl')
        qualification = dict(inherited, completed_utc=now(), binding=binding,
            inherited_binding=inherited['binding'], inherited_source=str(source_receipt),
            inherited_source_sha256=sha256(source_receipt),
            measured_prior_qualification_seconds=inherited['seconds'],
            seconds=time.monotonic() - qstart, qualification_replayed=False,
            scope='Reuse exact completed4M restart/timing checks with byte-identical fresh factory and production loop;inputs and optimizer parameters rechecked before fresh fitting.')
        write_json(directory / 'full-restart-qualification.json', qualification)
        qualifications[str(d)] = qualification
        del template, loaded, initial
        gc.collect()
    assert {name: array_sha(value) for name, value in arrays.items()} == fingerprints
    forecast = sum(v['target_forecast_with50percent_and120seconds'] for v in qualifications.values())
    guard(limits['fit_deadline_timestamp'])
    assert time.time() + forecast < limits['fit_deadline_timestamp'], 'measured forecast exceeds fit window'
    write_json(STUDY / 'fit-admission.json', {'status': 'admitted_after_full4M_restart_and_timing',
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
    for d in [2, 3]:
        directory, binding = out / f'{d}d', bindings[d]
        initial = np.load(paths(d)['initial'])
        embedding = fresh(d, affinities, initial)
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
        totals[str(d)] = receipt
        del embedding, payload
        gc.collect()
    assert {name: array_sha(value) for name, value in arrays.items()} == fingerprints
    for filename in ['data.f64.npy', 'indices.i64.npy', 'indptr.i64.npy']:
        checked(AFFINITY / filename, plan['input_sha256'][str(AFFINITY / filename)])
    write_json(out / 'terminal.json', {'status': 'complete', 'completed_utc': now(), 'endpoints': totals,
        'affinity_memory_and_files_unchanged': True, 'seconds': time.monotonic() - started,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'final_test_queries_used': False})


if __name__ == '__main__':
    with threadpool_limits(limits=4, user_api='blas'):
        run()
