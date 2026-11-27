"""Fresh normal-phase-only t-SNE; compact, immutable milestone snapshots."""
import gc
import importlib.metadata
import pickle
import signal
from openTSNE import OptimizationInterrupt
from threadpoolctl import threadpool_limits
from refinement_3d_common import *
from openTSNE import TSNE


def make_embedding(affinities, initial, jobs=16, verbose=False):
    model = TSNE(n_components=3, perplexity=100, initialization="pca",
        learning_rate="auto", initial_momentum=.8, final_momentum=.8,
        negative_gradient_method="bh", theta=.5, dof=1, max_step_norm=5,
        n_jobs=jobs, random_state=0, verbose=verbose)
    return model.prepare_initial(affinities=affinities, initialization=initial)
from compact_tsne_state import capture, restore, same, save


def run():
    started = time.monotonic(); plan = qualify(); w = window()
    deadline = w['fit_deadline_timestamp']
    out = STUDY/'fit'; out.mkdir(exist_ok=False)
    stopped = False; completed = 0; last_actual = 0
    def stop(*unused):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    def check():
        guard(deadline)
        if stopped:
            raise InterruptedError('Refinement interrupted')
    check()
    assert importlib.metadata.version('openTSNE') == '1.0.4'
    with (PARENT/'state.pkl').open('rb') as f:
        prior = pickle.load(f)
    assert prior['completed_iterations'] == 2250 and prior['binding'] == read(PARENT/'contract.json')
    affinities = prior['embedding'].affinities
    assert affinities.P.shape == (2000000, 2000000) and affinities.P.nnz == 924809226
    assert np.isfinite(affinities.P.data).all() and abs(float(affinities.P.sum())-1) < 1e-10
    fingerprints = {name: array_sha(getattr(affinities.P, name)) for name in ['data', 'indices', 'indptr']}
    assert fingerprints == plan['affinity_fingerprints']
    initial = np.load(STUDY/'initialization.f64.npy')
    native = np.asarray(np.load(NATIVE), dtype=np.float64)
    oracle = (native-native.mean(axis=0))*plan['scale']
    np.testing.assert_array_equal(initial, oracle)
    binding = {'contract_sha256': sha256(STUDY/'contract.json'), 'window_sha256': sha256(STUDY/'window.json'),
        'affinity_parent_sha256': plan['input_sha256'][str(PARENT/'state.pkl')],
        'affinity_fingerprints': fingerprints, 'initialization_sha256': plan['initialization_sha256'],
        'worker_sha256': sha256(Path(__file__)), 'openTSNE_version': '1.0.4',
        'numpy_version': np.__version__, 'normal_phase_only': True, 'early_exaggeration_steps': 0,
        'exaggeration': 1, 'momentum': .8, 'learning_rate': 'auto', 'maximum_normal_updates': 200, 'dimension': 3, 'negative_gradient_method': 'bh',
        'final_test_queries_used': False}
    def fresh():
        item = make_embedding(affinities, initial, jobs=16, verbose=False)
        assert item.optimizer.gains is None and item.optimizer.update is None
        np.testing.assert_array_equal(np.asarray(item), initial)
        return item
    del prior, native, oracle; gc.collect()
    # Exact full2M optimizer restart, with the large immutable affinity matrix
    # loaded by reference rather than copied into every serialized checkpoint.
    qstart = time.monotonic(); check()
    reference = fresh(); reference_started = time.monotonic()
    reference.optimize(4, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
    reference_seconds = time.monotonic()-reference_started
    expected = capture(reference, 4, binding)
    candidate = fresh(); candidate.optimize(2, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
    middle = capture(candidate, 2, binding)
    save(out/'qualification-middle.pkl', middle)
    with (out/'qualification-middle.pkl').open('rb') as f:
        loaded = pickle.load(f)
    same(middle, loaded)
    candidate = restore(loaded, affinities, binding)
    candidate.optimize(2, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
    kl_error = same(expected, capture(candidate, 4, binding), kl_atol=1e-10)
    same(middle, loaded)
    for name, digest in fingerprints.items():
        assert array_sha(getattr(affinities.P, name)) == digest
    check()
    write_json(STUDY/'full-restart-qualification.json', {'status': 'passed', 'completed_utc': now(),
        'binding': binding, 'four_vs_two_serialized_two_optimizer_arrays_exact': True,
        'caller_and_loaded_middle_unchanged': True, 'affinity_fingerprints_unchanged': True,
        'KL_absolute_difference': kl_error, 'KL_scalar_tolerance': 1e-10,
        'qualification_updates_discarded': True, 'seconds': time.monotonic()-qstart,
        'four_step_reference_seconds': reference_seconds,
        '200_step_forecast_with_50percent_and120seconds': reference_seconds/4*200*1.5+120,
        'compact_checkpoint_sha256': sha256(out/'qualification-middle.pkl')})
    if time.time()+reference_seconds/4*200*1.5+120 > deadline:
        raise TimeoutError('Measured full2M refinement speed does not fit remaining window')
    del candidate, reference, expected, middle, loaded; gc.collect()
    embedding = fresh()
    write_json(out/'contract.json', binding)
    fit_started = time.monotonic(); interrupted = None
    def callback(iteration, error, points):
        nonlocal last_actual, interrupted
        last_actual = completed+iteration-1
        try:
            check()
        except (InterruptedError, TimeoutError, MemoryError, RuntimeError) as exception:
            interrupted = repr(exception)
        write_json(out/'progress.json', {'status': 'optimizing', 'pid': os.getpid(),
            'completed_block_updates': completed, 'actual_updates_at_callback': last_actual,
            'iteration_about_to_update': completed+iteration, 'KL': float(error),
            'fit_seconds': time.monotonic()-fit_started, 'updated_utc': now()})
        return interrupted is not None
    while completed < 200:
        check()
        target = min(x for x in MILESTONES if x > completed)
        count = min(50, target-completed)
        try:
            embedding.optimize(count, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True,
                propagate_exception=True, callbacks=callback, callbacks_every_iters=5)
            completed += count
        except OptimizationInterrupt as error:
            embedding = error.final_embedding; completed = last_actual
        payload = capture(embedding, completed, binding)
        save(out/'state.pkl', payload)
        if completed in MILESTONES and interrupted is None:
            folder = out/f'i{completed:05d}'; folder.mkdir(exist_ok=False)
            os.link(out/'state.pkl', folder/'state.pkl')
            np.save(folder/'anchors.f64.npy', payload['coordinates'])
            write_json(folder/'complete.json', {'status': 'complete', 'binding': binding,
                'completed_updates': completed, 'checkpoint_sha256': sha256(folder/'state.pkl'),
                'coordinate_sha256': sha256(folder/'anchors.f64.npy'), 'completed_utc': now(),
                'fit_seconds': time.monotonic()-fit_started, 'KL': float(embedding.kl_divergence),
                'qualification_sha256': sha256(STUDY/'full-restart-qualification.json'),
                'final_test_queries_used': False})
        if interrupted:
            break
    for name, digest in fingerprints.items():
        assert array_sha(getattr(affinities.P, name)) == digest
    checked(PARENT/'state.pkl', binding['affinity_parent_sha256'])
    write_json(out/'terminal.json', {'status': 'complete' if completed == 200 else 'incomplete',
        'completed_updates': completed, 'interruption': interrupted,
        'fit_seconds': time.monotonic()-fit_started, 'total_seconds': time.monotonic()-started,
        'affinity_fingerprints_unchanged': True, 'completed_utc': now(), 'final_test_queries_used': False})
    if completed != 200:
        raise RuntimeError('Incomplete normal-phase refinement')


if __name__ == '__main__':
    with threadpool_limits(limits=4, user_api='blas'):
        run()
