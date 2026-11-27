"""Read-only production binding and actual-thread restart checks before queueing."""
import os
from pathlib import Path
import pickle
import resource
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
sys.path.insert(0, str(C/'native-init-tsne-code-v1'))
from native_init_tsne_common import (STUDY, BASELINE, PARENT, read, now, qualified,
    sha256, write_json, native_initialization, make_embedding, resource_reason)
from openTSNE import affinity, nearest_neighbors


def run():
    started = time.monotonic()
    deadline = time.time()+300
    output = STUDY/'binding-audit.json'
    if output.exists():
        raise FileExistsError(output)
    plan = qualified()
    with (PARENT/'state.pkl').open('rb') as stream:
        saved = pickle.load(stream)
    assert saved['completed_iterations'] == 2250
    assert saved['binding'] == read(PARENT/'contract.json')
    old = saved['embedding']
    initial = np.load(STUDY/'initialization.f32.npy')
    fresh = make_embedding(old.affinities, initial)
    assert fresh.gradient_descent_params == old.gradient_descent_params
    assert fresh.optimizer.gains is None and fresh.optimizer.update is None
    assert fresh.affinities.P is old.affinities.P
    assert fresh.affinities.P.shape == (2000000, 2000000)
    assert fresh.affinities.P.nnz == 924809226
    np.testing.assert_array_equal(fresh, initial.astype(np.float64))
    native = np.load(C/'training-generalization-v1/native-2d-training.f32.npy')
    np.testing.assert_array_equal(initial, native_initialization(native))
    settings = fresh.gradient_descent_params
    del fresh, old, saved
    import gc
    gc.collect()
    x = np.asarray(np.load(BASELINE/'graph/anchor-vectors.f32.npy', mmap_mode='r')[:512], dtype=np.float64)
    norms = np.sum(x*x, axis=1)
    squared = np.maximum(0, norms[:, None]+norms[None, :]-2*x@x.T)
    np.fill_diagonal(squared, np.inf)
    neighbors = np.argsort(squared, axis=1)[:, :90]
    distance = np.sqrt(np.take_along_axis(squared, neighbors, axis=1))
    source = affinity.PerplexityBasedNN(perplexity=30,
        knn_index=nearest_neighbors.PrecomputedNeighbors(neighbors, distance), n_jobs=16, random_state=0)
    compact = affinity.PrecomputedAffinities(source.P, normalize=False)
    cases = []
    for exaggeration in [12, 1]:
        full = make_embedding(compact, native_initialization(native[:512]), jobs=16, verbose=False)
        split = pickle.loads(pickle.dumps(full, protocol=pickle.HIGHEST_PROTOCOL))
        for i in range(2):
            for item in [full, split]:
                item.optimize(50, exaggeration=exaggeration, momentum=.8, learning_rate='auto', inplace=True)
            if i == 0:
                split = pickle.loads(pickle.dumps(split, protocol=pickle.HIGHEST_PROTOCOL))
        for a, b in [(np.asarray(full), np.asarray(split)),
                     (full.optimizer.gains, split.optimizer.gains), (full.optimizer.update, split.optimizer.update)]:
            np.testing.assert_array_equal(a, b)
        cases.append({'exaggeration': exaggeration, 'n_jobs': 16, 'rows': 512,
                      'successful_iteration_chunks': [50, 50], 'exact_coordinate_and_optimizer_resume': True})
    reason = resource_reason(deadline)
    if reason:
        raise RuntimeError(reason)
    write_json(output, {'status': 'passed', 'created_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'),
        'execution_sha256': sha256(STUDY/'execution.json'),
        'full2M_affinities_reused_without_optimizer': True,
        'all_gradient_descent_settings_identical_to_PCA_control': settings,
        'initialization_array_exact': True, 'actual_thread_restart_cases': cases,
        'scope': 'Full2M state/input binding; optimization restart fixtures use512 training-only rows, not full-scale quality.',
        'seconds': time.monotonic()-started,
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'worker_sha256': sha256(Path(__file__)), 'gpu_used': False, 'final_test_queries_used': False})
    print({'status': 'passed', 'seconds': time.monotonic()-started, 'output': str(output)})


if __name__ == '__main__':
    with threadpool_limits(limits=4, user_api='blas'):
        run()
