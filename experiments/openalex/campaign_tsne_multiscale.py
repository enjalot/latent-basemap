"""Fit an equal mixture of the already-tested p30 and p100 affinity models."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import signal
import time
import numpy as np
import psutil
from openTSNE import TSNE, affinity, nearest_neighbors
from threadpoolctl import threadpool_limits
from common import ROOT, disk_guard, sha256, write_json

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def save_state(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def mixed_affinities(neighbors, distances, seed, jobs=16):
    components = []
    for perplexity in [30, 100]:
        k = 3 * perplexity
        component = affinity.PerplexityBasedNN(perplexity=perplexity,
            knn_index=nearest_neighbors.PrecomputedNeighbors(neighbors[:, :k], distances[:, :k]),
            n_jobs=jobs, random_state=seed)
        components.append(component.P)
    probabilities = (components[0] + components[1]) * .5
    if abs(float(probabilities.sum()) - 1) > 1e-10 or not np.isfinite(probabilities.data).all():
        raise ValueError('Invalid mixed probabilities')
    return affinity.PrecomputedAffinities(probabilities, normalize=False)


def run(dimension, seed, final_iterations):
    campaign = json.loads((CAMPAIGN / 'contract.json').read_text())
    deadline = datetime.fromisoformat(campaign['deadline_utc'].replace('Z', '+00:00')).timestamp()
    graph = CAMPAIGN / 'tsne-graph'
    gr = json.loads((graph / 'complete.json').read_text())
    if gr['status'] != 'complete' or dimension not in [2, 3]:
        raise ValueError('Unqualified t-SNE configuration')
    for name, digest in gr['files'].items():
        if sha256(graph / name) != digest:
            raise ValueError('Changed t-SNE graph')
    k = 300
    out = CAMPAIGN / 'tsne' / f'p30x100-{dimension}d-s{seed}'
    out.mkdir(parents=True, exist_ok=True)
    binding = {'dimension': dimension, 'perplexity': [30, 100], 'seed': seed,
        'affinity': 'Equal mean of normalized joint p30(k90) and p100(k300) matrices',
        'followup_contract_sha256': sha256(CAMPAIGN / 'multiscale-tsne-contract.json'),
        'anchor_rows': gr['anchors'], 'graph_sha256': sha256(graph / 'complete.json'),
        'metric': 'cosine', 'k': k, 'initialization': 'PCA', 'early_exaggeration': 12,
        'early_iterations': 250, 'learning_rate': 'auto', 'momentum': .8, 'dof': 1,
        'negative_gradient_method': 'fft' if dimension == 2 else 'bh', 'n_jobs': 16,
        'native_milestones_total_iterations': [750, 1250, 2250],
        'openTSNE_version': importlib.metadata.version('openTSNE'),
        'numpy_version': np.__version__, 'worker_sha256': sha256(Path(__file__)),
        'final_test_queries_used': False, 'provider_reproduction': False}
    if (out / 'contract.json').exists() and json.loads((out / 'contract.json').read_text()) != binding:
        raise ValueError('t-SNE binding changed')
    write_json(out / 'contract.json', binding)
    requested = False
    def stop(*args):
        nonlocal requested
        requested = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    started = time.monotonic()
    iteration_offset = 0
    interrupted_reason = None
    def callback(iteration, error, points):
        nonlocal interrupted_reason
        available = psutil.virtual_memory().available
        write_json(out / 'progress.json', {'status': 'optimizing', 'iterations': iteration_offset + iteration,
            'kl_divergence': float(error), 'seconds_this_process': time.monotonic() - started,
            'pid': os.getpid(), 'rss_bytes': psutil.Process().memory_info().rss,
            'available_host_bytes': available, 'updated_utc': datetime.now(timezone.utc).isoformat()})
        if requested or time.time() >= deadline:
            interrupted_reason = 'signal_or_campaign_deadline'
        elif available < 16 * 2**30:
            interrupted_reason = 'host_memory_floor'
        try:
            disk_guard(ROOT)
        except RuntimeError:
            interrupted_reason = 'disk_floor'
        return interrupted_reason is not None
    checkpoint = out / 'state.pkl'
    with threadpool_limits(limits=4, user_api='blas'):
        if checkpoint.exists():
            with checkpoint.open('rb') as f:
                saved = pickle.load(f)
            if saved['binding'] != binding:
                raise ValueError('t-SNE state binding changed')
            embedding, completed = saved['embedding'], saved['completed_iterations']
        else:
            write_json(out / 'progress.json', {'status': 'building_affinities', 'pid': os.getpid(),
                'updated_utc': datetime.now(timezone.utc).isoformat()})
            neighbors = np.array(np.load(graph / 'neighbors.u32.npy', mmap_mode='r')[:, :k], dtype=np.int64)
            distances = np.array(np.load(graph / 'cosine-distance.f32.npy', mmap_mode='r')[:, :k], dtype=np.float64)
            affinities = mixed_affinities(neighbors, distances, seed, jobs=16)
            if not np.isfinite(affinities.P.data).all() or abs(float(affinities.P.sum()) - 1) > 1e-10:
                raise ValueError('Invalid t-SNE affinity probabilities')
            x = np.load(graph / 'anchor-vectors.f32.npy', mmap_mode='r')
            model = TSNE(n_components=dimension, perplexity=100, initialization='pca',
                learning_rate='auto', early_exaggeration=12, initial_momentum=.8, final_momentum=.8,
                negative_gradient_method=binding['negative_gradient_method'], n_jobs=16,
                random_state=seed, verbose=True)
            embedding = model.prepare_initial(x, affinities=affinities)
            completed = 0
        # Do not pickle a callback closure. Attach it only during optimize.
        while completed < final_iterations:
            if requested or time.time() >= deadline:
                interrupted_reason = 'signal_or_campaign_deadline'
                break
            iteration_offset = completed
            steps = min(50, final_iterations - completed)
            exaggeration = 12 if completed < 250 else 1
            if completed < 250:
                steps = min(steps, 250 - completed)
            from openTSNE import OptimizationInterrupt
            try:
                embedding.optimize(steps, exaggeration=exaggeration, momentum=.8,
                    learning_rate='auto', inplace=True, propagate_exception=True,
                    callbacks=callback, callbacks_every_iters=25)
                completed += steps
            except OptimizationInterrupt as error:
                embedding = error.final_embedding
                # The interruption can occur before a whole chunk has completed.
                progress = json.loads((out / 'progress.json').read_text())
                completed = progress['iterations']
            if not np.isfinite(embedding).all():
                raise ValueError('Nonfinite t-SNE positions')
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
    state = {'status': 'checkpointed' if interrupted_reason else 'complete',
        'completed_iterations': completed, 'reason': interrupted_reason,
        'seconds_this_process': time.monotonic() - started,
        'updated_utc': datetime.now(timezone.utc).isoformat()}
    write_json(out / 'progress.json', state)
    if not interrupted_reason:
        write_json(out / 'complete.json', {**binding, **state, 'checkpoint_sha256': sha256(checkpoint)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dimension', type=int, choices=[2, 3], default=2)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--iterations', type=int, choices=[750, 1250, 2250], default=2250)
    args = parser.parse_args()
    run(args.dimension, args.seed, args.iterations)
