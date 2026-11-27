"""Measure actual completed updates at an openTSNE callback interruption."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import resource
import sys
import time
import numpy as np
from openTSNE import TSNE, OptimizationInterrupt, affinity, initialization, nearest_neighbors
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C/'tsne-interruption-accounting-v1'
sys.path.insert(0, str(C/'priority-code-v1'))
from common import ROOT, sha256, write_json, disk_guard


def now():
    return datetime.now(timezone.utc).isoformat()


def run():
    started = time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or STUDY.exists():
        raise RuntimeError('Require fresh CPU-only diagnostic')
    STUDY.mkdir()
    package = Path(initialization.__file__).parent
    write_json(STUDY/'contract.json', {'status': 'registered', 'created_utc': now(),
        'population': 'first512 qualified training anchors only; no evaluation coordinates',
        'cases': ['2D FFT early12', '2D FFT normal1', '3D Barnes-Hut early12', '3D Barnes-Hut normal1'],
        'interruption_callback_iteration': 20, 'expected_completed_updates': 19,
        'reference': '19 ordinary steps, then31; compare interrupted50-step request stopped before20th update, then31',
        'checks': 'Exact coordinate, optimizer gain/update and affinity arrays; pickle interruption state before continuation',
        'n_jobs': 16, 'cpu_elapsed_cap_seconds': 300, 'rss_cap_gib': 4,
        'host_available_floor_gib': 16, 'free_disk_floor_gib': 150,
        'source_sha256': sha256(Path(__file__)), 'opentsne_source_sha256': sha256(package/'tsne.py'),
        'gpu_used': False, 'final_test_queries_used': False})
    def check():
        disk_guard(ROOT)
        available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:')))*1024
        if available < 16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 4*2**30:
            raise MemoryError('Diagnostic memory limit')
        if time.monotonic()-started > 300:
            raise TimeoutError('Diagnostic time cap')
    graph = C/'large-tsne-2m-v1/graph'
    graph_receipt = json.loads((graph/'complete.json').read_text())
    assert sha256(graph/'anchor-vectors.f32.npy') == graph_receipt['files']['anchor-vectors.f32.npy']
    x = np.asarray(np.load(graph/'anchor-vectors.f32.npy', mmap_mode='r')[:512], dtype=np.float64)
    norms = np.sum(x*x, axis=1)
    d = np.maximum(0, norms[:, None]+norms[None, :]-2*x@x.T)
    np.fill_diagonal(d, np.inf)
    ids = np.argsort(d, axis=1)[:, :90]
    distance = np.sqrt(np.take_along_axis(d, ids, axis=1))
    original = affinity.PerplexityBasedNN(perplexity=30,
        knn_index=nearest_neighbors.PrecomputedNeighbors(ids, distance), n_jobs=16, random_state=0)
    compact = affinity.PrecomputedAffinities(original.P, normalize=False)
    results = []
    for dim, backend in [(2, 'fft'), (3, 'bh')]:
        initial = np.array(np.load(C/f'training-generalization-v1/native-{dim}d-training.f32.npy', mmap_mode='r')[:512], dtype=np.float64)
        initial -= initial.mean(axis=0)
        initialization.rescale(initial, inplace=True)
        initialization.jitter(initial, inplace=True, random_state=0)
        for exaggeration in [12, 1]:
            check()
            template = TSNE(n_components=dim, negative_gradient_method=backend, n_jobs=16,
                initial_momentum=.8, final_momentum=.8, random_state=0).prepare_initial(
                    affinities=compact, initialization=initial)
            serialized = pickle.dumps(template, protocol=pickle.HIGHEST_PROTOCOL)
            reference, interrupted = [pickle.loads(serialized) for _ in range(2)]
            reference.optimize(19, exaggeration=exaggeration, momentum=.8, learning_rate='auto', inplace=True)
            seen = []
            def callback(iteration, error, points):
                seen.append(iteration)
                return iteration == 20
            try:
                interrupted.optimize(50, exaggeration=exaggeration, momentum=.8,
                    learning_rate='auto', inplace=True, callbacks=callback,
                    callbacks_every_iters=5, propagate_exception=True)
            except OptimizationInterrupt as exc:
                interrupted = exc.final_embedding
            else:
                raise AssertionError('Expected explicit interruption')
            assert seen == [5, 10, 15, 20]
            def equal(a, b):
                for left, right in [(np.asarray(a), np.asarray(b)),
                    (a.optimizer.gains, b.optimizer.gains), (a.optimizer.update, b.optimizer.update),
                    (a.affinities.P.data, b.affinities.P.data)]:
                    np.testing.assert_array_equal(left, right)
            equal(reference, interrupted)
            interrupted = pickle.loads(pickle.dumps(interrupted, protocol=pickle.HIGHEST_PROTOCOL))
            for item in [reference, interrupted]:
                item.optimize(31, exaggeration=exaggeration, momentum=.8, learning_rate='auto', inplace=True)
            equal(reference, interrupted)
            results.append({'dimension': dim, 'backend': backend, 'exaggeration': exaggeration,
                'callback_iteration': 20, 'actual_completed_updates': 19,
                'exact_match_to_explicit19_updates': True, 'exact_pickle_plus31_replay': True})
    check()
    write_json(STUDY/'complete.json', {'status': 'passed', 'created_utc': now(), 'cases': results,
        'contract_sha256': sha256(STUDY/'contract.json'), 'seconds': time.monotonic()-started,
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'scope': 'Interruption accounting only; ordinary completed50-step milestones are unaffected.',
        'gpu_used': False, 'final_test_queries_used': False})
    print({'status': 'passed', 'cases': len(results), 'seconds': time.monotonic()-started})


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4, user_api='blas'):
            run()
    except BaseException as exc:
        if STUDY.exists() and not (STUDY/'error.json').exists():
            write_json(STUDY/'error.json', {'status': 'failed', 'error': repr(exc), 'utc': now()})
        raise
