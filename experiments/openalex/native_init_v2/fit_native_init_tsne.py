"""Same fitted joint affinities and schedule, a fresh optimizer and native initialization."""
import gc
import importlib.metadata
import os
from pathlib import Path
import pickle
import resource
import signal
import time
import numpy as np
from openTSNE import OptimizationInterrupt
from threadpoolctl import threadpool_limits
from native_init_tsne_common import (C, STUDY, PARENT, read, now, checked, qualified,
    sha256, write_json, resource_reason, available_host, native_initialization, make_embedding, save_state)


def run():
    started = time.monotonic()
    if (STUDY/'fit').exists():
        raise FileExistsError('Preserve previous scientific attempt')
    plan = qualified()
    window = read(STUDY/'window.json')
    checked(STUDY/'contract.json', window['contract_sha256'])
    deadline = window['fit_deadline_timestamp']
    out = STUDY/'fit'
    out.mkdir()
    stopped, completed, offset = False, 0, 0
    last_iteration, interruption = 0, None
    def stop(*args):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    def reason():
        return 'signal' if stopped else resource_reason(deadline)
    def progress(status, **extra):
        write_json(out/'progress.json', {'status': status, 'pid': os.getpid(),
            'updated_utc': now(), 'completed_iterations': completed,
            'seconds': time.monotonic()-started, 'available_host_bytes': available_host(),
            'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, **extra})
    def callback(iteration, error, points):
        nonlocal last_iteration, interruption
        last_iteration = offset+iteration-1  # Callback precedes this update.
        interruption = reason()
        progress('optimizing', successful_iterations_at_callback=last_iteration,
                 iteration_about_to_update=offset+iteration, kl_divergence=float(error))
        return interruption is not None
    progress('loading_completed_affinities')
    if reason():
        raise RuntimeError(reason())
    # This completed2D pickle is immutable; the live3D pickle is never read.
    with (PARENT/'state.pkl').open('rb') as stream:
        saved = pickle.load(stream)
    if saved['completed_iterations'] != 2250 or saved['binding'] != read(PARENT/'contract.json'):
        raise ValueError('Wrong completed affinity parent')
    old = saved['embedding']
    affinities = old.affinities
    if affinities.P.shape != (2000000, 2000000) or affinities.P.nnz != 924809226:
        raise ValueError('Changed joint affinity population')
    if not np.isfinite(affinities.P.data).all() or abs(float(affinities.P.sum())-1) > 1e-10:
        raise ValueError('Invalid joint affinity matrix')
    initial = np.load(STUDY/'initialization.f32.npy')
    source = np.load(C/'training-generalization-v1/native-2d-training.f32.npy')
    np.testing.assert_array_equal(initial, native_initialization(source))
    embedding = make_embedding(affinities, initial)
    if embedding.gradient_descent_params != old.gradient_descent_params:
        raise ValueError('Optimization settings differ from completed PCA control')
    if embedding.optimizer.gains is not None or embedding.optimizer.update is not None:
        raise ValueError('Optimizer state was inherited')
    np.testing.assert_array_equal(embedding, initial.astype(np.float64))
    binding = {'study_contract_sha256': sha256(STUDY/'contract.json'),
        'window_sha256': sha256(STUDY/'window.json'), 'dimension': 2, 'anchor_rows': 2000000,
        'initialization': plan['initialization'], 'initialization_sha256': plan['initialization_sha256'],
        'joint_affinities_parent_sha256': plan['input_sha256'][str(PARENT/'state.pkl')],
        'perplexity': 100, 'seed': 0, 'dof': 1, 'early_exaggeration': 12,
        'early_iterations': 250, 'momentum': .8, 'learning_rate': 'auto',
        'negative_gradient_method': 'fft', 'n_jobs': 16,
        'gradient_descent_params': embedding.gradient_descent_params,
        'fresh_optimizer': True, 'openTSNE_version': importlib.metadata.version('openTSNE'),
        'numpy_version': np.__version__, 'worker_sha256': sha256(Path(__file__)),
        'final_test_queries_used': False, 'gpu_used': False}
    write_json(out/'contract.json', binding)
    del old, saved, affinities, initial, source
    gc.collect()
    with threadpool_limits(limits=4, user_api='blas'):
        while completed < 2250:
            interruption = reason()
            if interruption:
                break
            offset = completed
            try:
                embedding.optimize(50, exaggeration=12 if completed < 250 else 1,
                    momentum=.8, learning_rate='auto', inplace=True, propagate_exception=True,
                    callbacks=callback, callbacks_every_iters=5)
                completed += 50
            except OptimizationInterrupt as exc:
                embedding = exc.final_embedding
                completed = last_iteration
            if not np.isfinite(embedding).all():
                raise ValueError('Nonfinite t-SNE coordinates')
            progress('saving_checkpoint')
            save_state(out/'state.pkl', {'binding': binding, 'embedding': embedding,
                                         'completed_iterations': completed})
            if completed in plan['milestones_total_iterations']:
                folder = out/f'i{completed:05d}'
                folder.mkdir()
                np.save(folder/'anchors.f32.npy', np.asarray(embedding, dtype=np.float32))
                write_json(folder/'complete.json', {**binding, 'status': 'complete',
                    'completed_iterations': completed, 'coordinate_sha256': sha256(folder/'anchors.f32.npy'),
                    'kl_divergence': float(embedding.kl_divergence),
                    'seconds_this_process': time.monotonic()-started, 'completed_utc': now()})
            if interruption:
                break
    progress('complete' if completed == 2250 else 'incomplete', reason=interruption)
    write_json(out/'terminal.json', {**binding, 'status': 'complete' if completed == 2250 else 'incomplete',
        'completed_iterations': completed, 'reason': interruption, 'seconds': time.monotonic()-started,
        'checkpoint_sha256': sha256(out/'state.pkl') if (out/'state.pkl').exists() else None,
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'completed_utc': now()})


if __name__ == '__main__':
    try:
        run()
    except BaseException as exc:
        if not (STUDY/'fit-error.json').exists():
            write_json(STUDY/'fit-error.json', {'status': 'failed', 'error': repr(exc), 'utc': now()})
        raise
