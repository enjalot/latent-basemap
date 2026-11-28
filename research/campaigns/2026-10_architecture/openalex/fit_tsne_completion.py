"""Qualify and continue the terminal3D optimizer state without changing its parent."""
import argparse
import gc
import importlib.metadata
import pickle
import signal
from openTSNE import OptimizationInterrupt
from threadpoolctl import threadpool_limits
from tsne_completion_common import *


def load_parent(plan, decision, check):
    check(stage='loading_parent')
    with (PARENT/'state.pkl').open('rb') as stream:
        saved = pickle.load(stream)
    assert saved['binding'] == read(PARENT/'contract.json')
    binding = saved['binding']
    assert binding['dimension'] == 3 and binding['anchor_rows'] == 2000000
    assert binding['negative_gradient_method'] == 'bh' and binding['n_jobs'] == 16
    assert binding['perplexity'] == 100 and binding['seed'] == 0 and binding['dof'] == 1
    assert binding['openTSNE_version'] == importlib.metadata.version('openTSNE')
    assert binding['numpy_version'] == np.__version__
    log = (BASELINE/'fit-3d.log').read_text()
    assert log.count('===> Calculating PCA-based initialization...') == 1
    accounting = decode_saved_count(log, saved['completed_iterations'])
    for i, call in enumerate(accounting['calls']):
        expected = 12 if i < 5 else 1
        assert call['exaggeration'] == expected
        assert abs(call['learning_rate_printed']-2000000/expected) < .0051
    completed = accounting['actual_completed_updates']
    assert 1250 <= completed < 2250
    embedding = saved['embedding']; del saved
    assert embedding.shape == (2000000, 3) and embedding.dtype == np.float64
    assert embedding.gradient_descent_params['n_jobs'] == 16
    assert embedding.gradient_descent_params['negative_gradient_method'] == 'bh'
    for array in [np.asarray(embedding), embedding.optimizer.gains, embedding.optimizer.update]:
        assert array.shape == (2000000, 3) and np.isfinite(array).all()
    matrix = embedding.affinities.P
    assert matrix.format == 'csr' and matrix.shape == (2000000, 2000000) and matrix.nnz == 924809226
    for begin in range(0, len(matrix.data), 2**20):
        check(stage='checking_affinities')
        assert np.isfinite(matrix.data[begin:begin+2**20]).all()
        assert np.all(matrix.data[begin:begin+2**20] >= 0)
    assert abs(float(matrix.sum())-1) < 1e-10
    assert np.all(matrix.diagonal() == 0)
    for row in read(C/'affinity-fittedP-audit-v1/complete.json')['pair_probability_witnesses']:
        np.testing.assert_allclose(matrix[row['source'], row['target']], row['probability'], atol=1e-19, rtol=1e-12)
    return embedding, accounting


def fingerprints(embedding):
    return {name: array_sha(array) for name, array in {
        'coordinates': np.asarray(embedding), 'gains': embedding.optimizer.gains,
        'update': embedding.optimizer.update, 'P_data': embedding.affinities.P.data,
        'P_indices': embedding.affinities.P.indices, 'P_indptr': embedding.affinities.P.indptr}.items()}


def preflight():
    started = time.monotonic(); plan = qualified(); decision = reviewed_parent(plan)
    if (STUDY/'parent-qualification.json').exists():
        raise FileExistsError('No repeated qualification attempt')
    window = read(STUDY/'window.json')
    check = Guard('qualification', min(time.time()+300, window['fit_deadline_timestamp']))
    reference, accounting = load_parent(plan, decision, check)
    source_fingerprints = fingerprints(reference)
    calls = [r for r in accounting['calls'] if r['completed50']]
    rate = max(r['seconds']/50 for r in calls[-5:])
    forecast = (2250-accounting['actual_completed_updates'])*rate*1.35+180
    if forecast > window['fit_deadline_timestamp']-time.time():
        raise TimeoutError('Remaining fit forecast exceeds its original admitted window')
    check(stage='full_state_two_step_reference')
    reference.optimize(2, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
    expected = [np.array(np.asarray(reference)), np.array(reference.optimizer.gains), np.array(reference.optimizer.update)]
    reference_affinities = {name: array_sha(array) for name, array in {
        'P_data': reference.affinities.P.data, 'P_indices': reference.affinities.P.indices,
        'P_indptr': reference.affinities.P.indptr}.items()}
    del reference; gc.collect()
    candidate, repeated = load_parent(plan, decision, check)
    assert repeated == accounting
    check(stage='full_state_one_step_then_pickle')
    candidate.optimize(1, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
    serialized = pickle.dumps(candidate, protocol=pickle.HIGHEST_PROTOCOL)
    del candidate; gc.collect()
    check(stage='full_state_pickle_restore')
    candidate = pickle.loads(serialized)
    del serialized; gc.collect()
    candidate.optimize(1, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
    for actual, wanted in zip([np.asarray(candidate), candidate.optimizer.gains, candidate.optimizer.update], expected):
        np.testing.assert_array_equal(actual, wanted)
    final_fingerprints = fingerprints(candidate)
    for name, digest in reference_affinities.items():
        assert final_fingerprints[name] == digest == source_fingerprints[name]
    check(stage='qualification_complete')
    checked(PARENT/'state.pkl', decision['evidence_sha256'][str(PARENT/'state.pkl')])
    if forecast > window['fit_deadline_timestamp']-time.time():
        raise TimeoutError('Qualification consumed necessary fit margin')
    write_json(STUDY/'parent-qualification.json', {'status': 'passed', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'decision_sha256': sha256(STUDY/'decision.json'),
        'parent_state_sha256': decision['evidence_sha256'][str(PARENT/'state.pkl')],
        'accounting': accounting, 'source_fingerprints': source_fingerprints,
        'full2m_state_two_vs_one_pickle_one_exact': True, 'qualification_updates_discarded': True,
        'forecast_fit_with_headroom_seconds': forecast, 'recent_slowest_seconds_per_update': rate,
        'gradient_descent_params': candidate.gradient_descent_params,
        'seconds': time.monotonic()-started, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'worker_sha256': sha256(Path(__file__)), 'final_test_queries_used': False})


def save_state(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def fit():
    started = time.monotonic(); plan = qualified(); decision = reviewed_parent(plan)
    qualification = read(STUDY/'parent-qualification.json')
    assert qualification['status'] == 'passed' and qualification['qualification_updates_discarded']
    checked(STUDY/'decision.json', qualification['decision_sha256'])
    window = read(STUDY/'window.json'); deadline = window['fit_deadline_timestamp']
    check = Guard('fit', deadline)
    out = STUDY/'fit'; out.mkdir()
    embedding, accounting = load_parent(plan, decision, check)
    assert accounting == qualification['accounting']
    assert fingerprints(embedding) == qualification['source_fingerprints']
    completed = accounting['actual_completed_updates']; parent_completed = completed
    stopped, interruption, offset, actual_at_callback = False, None, completed, completed
    def stop(*_):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    def reason():
        return 'signal' if stopped else resource_reason(deadline)
    def progress(status, **details):
        write_json(out/'progress.json', {'status': status, 'pid': os.getpid(), 'updated_utc': now(),
            'actual_completed_updates': completed, 'parent_actual_updates': parent_completed,
            'seconds': time.monotonic()-started, **details})
    def callback(iteration, error, points):
        nonlocal actual_at_callback, interruption
        actual_at_callback = offset+iteration-1
        interruption = reason()
        progress('optimizing', actual_updates_at_callback=actual_at_callback,
                 iteration_about_to_update=offset+iteration, kl_divergence=float(error))
        return interruption is not None
    binding = {'contract_sha256': sha256(STUDY/'contract.json'),
        'qualification_sha256': sha256(STUDY/'parent-qualification.json'),
        'window_sha256': sha256(STUDY/'window.json'), 'parent_state_sha256': qualification['parent_state_sha256'],
        'parent_actual_updates': parent_completed, 'target_actual_updates': 2250,
        'dimension': 3, 'anchors': 2000000, 'worker_sha256': sha256(Path(__file__)),
        'gradient_descent_params': embedding.gradient_descent_params, 'optimizer_inherited': True,
        'final_test_queries_used': False, 'gpu_used': False}
    write_json(out/'contract.json', binding)
    while completed < 2250:
        interruption = reason()
        if interruption:
            break
        offset = completed; steps = min(50, 2250-completed)
        try:
            embedding.optimize(steps, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True,
                callbacks=callback, callbacks_every_iters=5, propagate_exception=True)
            completed += steps
        except OptimizationInterrupt as error:
            embedding = error.final_embedding; completed = actual_at_callback
        assert np.isfinite(embedding).all()
        progress('saving_checkpoint')
        save_state(out/'state.pkl', {'binding': binding, 'embedding': embedding,
                                    'actual_completed_updates': completed})
        if interruption:
            break
    progress('complete' if completed == 2250 else 'incomplete', reason=interruption)
    receipt = {**binding, 'status': 'complete' if completed == 2250 else 'incomplete',
        'actual_completed_updates': completed, 'additional_actual_updates': completed-parent_completed,
        'reason': interruption, 'seconds': time.monotonic()-started,
        'checkpoint_sha256': sha256(out/'state.pkl') if (out/'state.pkl').exists() else None,
        'completed_utc': now(), 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
    if completed == 2250:
        np.save(out/'anchors.f32.npy', np.asarray(embedding, dtype=np.float32))
        receipt['coordinate_sha256'] = sha256(out/'anchors.f32.npy')
        receipt['final_fingerprints'] = fingerprints(embedding)
        for key in ['P_data', 'P_indices', 'P_indptr']:
            assert receipt['final_fingerprints'][key] == qualification['source_fingerprints'][key]
        checked(PARENT/'state.pkl', qualification['parent_state_sha256'])
        write_json(out/'complete.json', receipt)
    write_json(out/'terminal.json', receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=['qualify', 'fit'], required=True)
    args = parser.parse_args()
    try:
        with threadpool_limits(limits=4, user_api='blas'):
            preflight() if args.stage == 'qualify' else fit()
    except BaseException as error:
        path = STUDY/f'{args.stage}-error.json'
        if not path.exists():
            write_json(path, {'status': 'failed', 'error': repr(error), 'utc': now()})
        raise
