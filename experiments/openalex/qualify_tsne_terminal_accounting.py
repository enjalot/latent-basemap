"""Qualify terminal-count decoding without reading the running3D checkpoint."""
from contextlib import redirect_stdout
from datetime import datetime, timezone
import gc
import io
import json
import os
from pathlib import Path
import pickle
import resource
import signal
import sys
import time
import numpy as np
from openTSNE import TSNE, OptimizationInterrupt, affinity, initialization, nearest_neighbors
from threadpoolctl import threadpool_limits
from tsne_terminal_accounting import decode_saved_count

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY, CODE = C/'tsne-terminal-accounting-v1', C/'tsne-terminal-accounting-code-v1'
sys.path.insert(0, str(C/'priority-code-v1'))
from common import ROOT, sha256, write_json, disk_guard


def now():
    return datetime.now(timezone.utc).isoformat()


def run():
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    if STUDY.exists():
        raise FileExistsError('Preserve existing qualification')
    manifest = json.loads((CODE/'manifest.json').read_text())
    for name, digest in manifest.items():
        assert sha256(CODE/name) == digest
    graph = C/'large-tsne-2m-v1/graph'
    graph_receipt = json.loads((graph/'complete.json').read_text())
    package = Path(initialization.__file__).parent
    STUDY.mkdir()
    write_json(STUDY/'contract.json', {'status': 'registered', 'created_utc': now(),
        'purpose': 'Resolve legacy interrupted checkpoint counts before any post-terminal continuation decision.',
        'population': 'First512 qualified training anchors; no development or final queries.',
        'cases': ['normal50', 'interrupt5', 'interrupt20', 'interrupt50'],
        'comparison': 'Exact coordinates, optimizer gains/update and affinity arrays against the actual completed update count; pickle and continue both to100.',
        'logging': 'Ordered50-step call starts and completion lines; completion print follows the50th update. Reject interior interruption/restart or inconsistent saved counts.',
        'live_checkpoint_read': False, 'production_fit_changed': False,
        'source_sha256': {str(graph/'anchor-vectors.f32.npy'): graph_receipt['files']['anchor-vectors.f32.npy'],
            str(C/'training-generalization-v1/native-3d-training.f32.npy'): '39ac373be6cd4038cc69c3c155f1ffead8434d0e856205f49ffedd4802ef7ead',
            str(package/'tsne.py'): sha256(package/'tsne.py'),
            str(C/'priority-code-v1/campaign_large_tsne.py'): '28ebe852b5b4c5c43f125172d00da25ff41149820cce83d31c95be95100f6157'},
        'manifest_sha256': sha256(CODE/'manifest.json'), 'cpu_threads': 4,
        'cpu_elapsed_cap_seconds': 120, 'rss_cap_gib': 4, 'available_host_floor_gib': 16,
        'free_disk_floor_gib': 150, 'additional_storage_plan_gib': .05,
        'campaign_storage_plan_gib': 172.85, 'gpu_used': False, 'quality_scores_computed': False})
    def check():
        disk_guard(ROOT, .05*2**30)
        available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:')))*1024
        if available < 16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 4*2**30:
            raise MemoryError('Qualification resource floor')
        if time.monotonic()-started > 120 or time.time() >= 1792283127:
            raise TimeoutError('Qualification or campaign deadline')
    plan = json.loads((STUDY/'contract.json').read_text())
    for path, digest in plan['source_sha256'].items():
        check(); assert sha256(path) == digest
    x = np.asarray(np.load(graph/'anchor-vectors.f32.npy', mmap_mode='r')[:512], dtype=np.float64)
    norm = np.sum(x*x, axis=1)
    distances = np.maximum(0, norm[:, None]+norm[None, :]-2*x@x.T)
    np.fill_diagonal(distances, np.inf)
    neighbors = np.argsort(distances, axis=1)[:, :90]
    distances = np.sqrt(np.take_along_axis(distances, neighbors, axis=1))
    original = affinity.PerplexityBasedNN(perplexity=30,
        knn_index=nearest_neighbors.PrecomputedNeighbors(neighbors, distances), n_jobs=4, random_state=0)
    compact = affinity.PrecomputedAffinities(original.P, normalize=False)
    initial = np.array(np.load(C/'training-generalization-v1/native-3d-training.f32.npy', mmap_mode='r')[:512], dtype=np.float64)
    initial -= initial.mean(axis=0); initialization.rescale(initial, inplace=True)
    model = TSNE(n_components=3, negative_gradient_method='bh', n_jobs=4,
        initial_momentum=.8, final_momentum=.8, random_state=0, verbose=True)
    template = model.prepare_initial(affinities=compact, initialization=initial)
    serialized = pickle.dumps(template, protocol=pickle.HIGHEST_PROTOCOL)
    def equal(a, b):
        for left, right in [(np.asarray(a), np.asarray(b)), (a.optimizer.gains, b.optimizer.gains),
                            (a.optimizer.update, b.optimizer.update), (a.affinities.P.data, b.affinities.P.data),
                            (a.affinities.P.indices, b.affinities.P.indices), (a.affinities.P.indptr, b.affinities.P.indptr)]:
            np.testing.assert_array_equal(left, right)
    results = []
    for trigger in [None, 5, 20, 50]:
        check(); actual_count = 50 if trigger is None else trigger-1
        candidate, reference = [pickle.loads(serialized) for _ in range(2)]
        stream = io.StringIO()
        with redirect_stdout(stream):
            try:
                candidate.optimize(50, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True,
                    callbacks=lambda iteration, error, points: iteration == trigger,
                    callbacks_every_iters=5, propagate_exception=True)
            except OptimizationInterrupt as error:
                assert trigger is not None; candidate = error.final_embedding
        log = stream.getvalue(); key = 'normal50' if trigger is None else f'interrupt{trigger}'
        (STUDY/f'{key}.log').write_text(log)
        accounting = decode_saved_count(log, 50 if trigger is None else trigger)
        assert accounting['actual_completed_updates'] == actual_count
        with redirect_stdout(io.StringIO()):
            reference.optimize(actual_count, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
        equal(candidate, reference)
        candidate = pickle.loads(pickle.dumps(candidate, protocol=pickle.HIGHEST_PROTOCOL))
        with redirect_stdout(io.StringIO()):
            for item in [candidate, reference]:
                item.optimize(100-actual_count, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
        equal(candidate, reference)
        results.append({'case': key, 'accounting': accounting, 'exact_actual_step_match': True,
                        'exact_pickle_continuation_to100': True, 'log_sha256': sha256(STUDY/f'{key}.log')})
        del candidate, reference; gc.collect()
    full = (STUDY/'normal50.log').read_text()
    partial = (STUDY/'interrupt50.log').read_text()
    assert decode_saved_count(full+partial, 100)['actual_completed_updates'] == 99
    assert decode_saved_count(full+full, 100)['actual_completed_updates'] == 100
    assert decode_saved_count(full+partial, 50)['actual_completed_updates'] == 50
    assert decode_saved_count(full+full, 50)['actual_completed_updates'] == 50
    for malformed, count in [('', 50), (partial+full, 100), (full, 55), (partial, 49)]:
        try:
            decode_saved_count(malformed, count)
        except ValueError:
            pass
        else:
            raise AssertionError('Malformed accounting accepted')
    check()
    write_json(STUDY/'complete.json', {'status': 'passed', 'completed_utc': now(), 'cases': results,
        'completed_and_interrupted50_are_distinguished': True,
        'stale_atomic_checkpoint_and_malformed_log_cases': 'passed',
        'contract_sha256': sha256(STUDY/'contract.json'), 'seconds': time.monotonic()-started,
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'scope': 'Small3D Barnes-Hut qualification, four threads; no claim of a full-scale continuation result.',
        'live_checkpoint_read': False, 'gpu_used': False, 'quality_scores_computed': False})
    print({'status': 'passed', 'seconds': time.monotonic()-started}, flush=True)


if __name__ == '__main__':
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Qualification wall-time cap')))
    signal.setitimer(signal.ITIMER_REAL, 120)
    try:
        with threadpool_limits(limits=4, user_api='blas'):
            run()
    except BaseException as error:
        if STUDY.exists() and not (STUDY/'error.json').exists():
            write_json(STUDY/'error.json', {'status': 'failed', 'utc': now(), 'error': repr(error)})
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
