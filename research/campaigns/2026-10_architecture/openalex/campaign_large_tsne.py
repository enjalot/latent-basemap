"""Fit the registered2M-anchor t-SNE controls with a shared, fixed time cap."""
import argparse
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import signal
import time
import numpy as np
import psutil
from openTSNE import TSNE, OptimizationInterrupt, affinity, nearest_neighbors
from threadpoolctl import threadpool_limits
from common import ROOT, disk_guard, sha256, write_json
from prepare_large_tsne import STUDY


def compact_affinity(neighbors, distances, perplexity=100, seed=0, jobs=16):
    original = affinity.PerplexityBasedNN(perplexity=perplexity,
        knn_index=nearest_neighbors.PrecomputedNeighbors(neighbors, distances),
        n_jobs=jobs, random_state=seed)
    if not np.isfinite(original.P.data).all() or abs(float(original.P.sum()) - 1) > 1e-10:
        raise ValueError('Invalid joint affinity probabilities')
    return affinity.PrecomputedAffinities(original.P, normalize=False)


def save_state(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def run(dimension):
    plan = json.loads((STUDY / 'contract.json').read_text())
    window = json.loads((STUDY / 'fit-window.json').read_text())
    contract_hash = sha256(STUDY / 'contract.json')
    if window['large_contract_sha256'] != contract_hash or dimension not in plan['fit']['dimensions']:
        raise ValueError('Invalid fit admission')
    deadline = min(datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp(),
                   window['deadline_timestamp'])
    graph = STUDY / 'graph'
    gr = json.loads((graph / 'complete.json').read_text())
    if gr['status'] != 'complete' or gr['large_contract_sha256'] != contract_hash or gr['anchors'] != 2000000:
        raise ValueError('Unqualified large-anchor graph')
    for name, digest in gr['files'].items():
        if sha256(graph / name) != digest:
            raise ValueError('Changed affinity graph')
    out = STUDY / 'fits' / f'p100-{dimension}d-s0'
    out.mkdir(parents=True, exist_ok=True)
    binding = {'dimension': dimension, 'perplexity': 100, 'seed': 0, 'anchor_rows': gr['anchors'],
        'large_contract_sha256': contract_hash, 'graph_sha256': sha256(graph / 'complete.json'),
        'window_sha256': sha256(STUDY / 'fit-window.json'), 'metric': 'cosine', 'k': 300,
        'initialization': 'PCA', 'early_exaggeration': 12, 'early_iterations': 250,
        'learning_rate': 'auto', 'momentum': .8, 'dof': 1,
        'negative_gradient_method': 'fft' if dimension == 2 else 'bh', 'n_jobs': 16,
        'milestones_total_iterations': [750, 1250, 2250],
        'checkpoint_storage': 'Precomputed joint P; no redundant KNN arrays',
        'openTSNE_version': importlib.metadata.version('openTSNE'), 'numpy_version': np.__version__,
        'worker_sha256': sha256(Path(__file__)), 'final_test_queries_used': False}
    if (out / 'contract.json').exists() and json.loads((out / 'contract.json').read_text()) != binding:
        raise ValueError('Changed fit binding')
    write_json(out / 'contract.json', binding)
    requested = False
    def stop(*args):
        nonlocal requested
        requested = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    started = time.monotonic()
    completed, iteration_offset, interrupted_reason = 0, 0, None
    def guard():
        if requested:
            return 'signal'
        if time.time() >= deadline:
            return 'shared_fit_time_cap_or_campaign_deadline'
        if psutil.virtual_memory().available < 16 * 2**30:
            return 'host_memory_floor'
        try:
            disk_guard(ROOT)
        except RuntimeError:
            return 'disk_floor'
        return None
    def progress(state, **kw):
        write_json(out / 'progress.json', {'status': state, 'completed_iterations': completed,
            'pid': os.getpid(), 'seconds_this_process': time.monotonic() - started,
            'available_host_bytes': psutil.virtual_memory().available,
            'rss_bytes': psutil.Process().memory_info().rss,
            'updated_utc': datetime.now(timezone.utc).isoformat(), **kw})
    def callback(iteration, error, points):
        nonlocal interrupted_reason
        progress('optimizing', iterations=iteration_offset + iteration, kl_divergence=float(error))
        interrupted_reason = guard()
        return interrupted_reason is not None
    checkpoint = out / 'state.pkl'
    with threadpool_limits(limits=4, user_api='blas'):
        if guard():
            progress('checkpointed', reason=guard()); return
        if checkpoint.exists():
            with checkpoint.open('rb') as f:
                saved = pickle.load(f)
            if saved['binding'] != binding:
                raise ValueError('Changed fit checkpoint binding')
            embedding, completed = saved['embedding'], saved['completed_iterations']
            del saved
        else:
            progress('building_affinities')
            neighbors = np.array(np.load(graph / 'neighbors.u32.npy', mmap_mode='r'), dtype=np.int64)
            distances = np.array(np.load(graph / 'cosine-distance.f32.npy', mmap_mode='r'), dtype=np.float64)
            affinities = compact_affinity(neighbors, distances)
            del neighbors, distances
            gc.collect()
            progress('initializing', affinity_nnz=int(affinities.P.nnz),
                affinity_bytes=sum(a.nbytes for a in [affinities.P.data, affinities.P.indices, affinities.P.indptr]))
            if guard():
                progress('checkpointed', reason=guard(), initialization_completed=False); return
            x = np.load(graph / 'anchor-vectors.f32.npy', mmap_mode='r')
            model = TSNE(n_components=dimension, perplexity=100, initialization='pca',
                learning_rate='auto', early_exaggeration=12, initial_momentum=.8, final_momentum=.8,
                negative_gradient_method=binding['negative_gradient_method'], n_jobs=16,
                random_state=0, verbose=True)
            embedding = model.prepare_initial(x, affinities=affinities)
            del x, model, affinities
            gc.collect()
        while completed < 2250:
            interrupted_reason = guard()
            if interrupted_reason:
                break
            iteration_offset = completed
            steps = min(50, 2250 - completed, 250 - completed if completed < 250 else 50)
            try:
                embedding.optimize(steps, exaggeration=12 if completed < 250 else 1,
                    momentum=.8, learning_rate='auto', inplace=True, propagate_exception=True,
                    callbacks=callback, callbacks_every_iters=5)
                completed += steps
            except OptimizationInterrupt as exc:
                embedding = exc.final_embedding
                completed = json.loads((out / 'progress.json').read_text())['iterations']
            if not np.isfinite(embedding).all():
                raise ValueError('Nonfinite t-SNE coordinates')
            progress('saving_checkpoint')
            save_state(checkpoint, {'binding': binding, 'embedding': embedding, 'completed_iterations': completed})
            if completed in [750, 1250, 2250]:
                snapshot = out / f'i{completed:05d}'
                snapshot.mkdir(exist_ok=False)
                np.save(snapshot / 'anchors.f32.npy', np.asarray(embedding, dtype=np.float32))
                write_json(snapshot / 'complete.json', {**binding, 'status': 'complete',
                    'completed_iterations': completed, 'coordinate_sha256': sha256(snapshot / 'anchors.f32.npy'),
                    'kl_divergence': float(embedding.kl_divergence),
                    'seconds_this_process': time.monotonic() - started,
                    'completed_utc': datetime.now(timezone.utc).isoformat()})
            if interrupted_reason:
                break
        progress('checkpointed' if interrupted_reason else 'complete', reason=interrupted_reason)
        if not interrupted_reason:
            write_json(out / 'complete.json', {**binding, 'status': 'complete',
                'completed_iterations': completed, 'seconds_this_process': time.monotonic() - started,
                'checkpoint_sha256': sha256(checkpoint), 'completed_utc': datetime.now(timezone.utc).isoformat()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dimension', type=int, choices=[2, 3], required=True)
    run(parser.parse_args().dimension)
