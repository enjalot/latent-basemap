"""Qualify retained parent-prefix snapshots against the same full200-epoch fit."""
import gc
import hashlib
import os
from pathlib import Path
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, read, write, now, sha, checked, guard
from monet_roles import header

VENDOR = C / 'window-umap-source-v1'
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(C / 'local-window-preflight-code-v2'))
import umap
from local_math import parameters, similarity, alignment_fixture

OUT = H / 'monet-parent-prefix-canary-v1'
GRAPHS = H / 'monet-local-graphs-v1'
ROLES = H / 'monet-regional-roles-v1'
D = Path('/data2/monet')
S = Path('/data/latent-basemap/sandbox')


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def fit(d, w, destination, replay):
    check(); started = time.monotonic()
    graph = GRAPHS / f'{d}d-w{w:02d}'; record = read(graph / 'complete.json')
    assert record['status'] == 'complete' and not record['candidate_quality_computed']
    for name, digest in record['files'].items(): checked(graph / name, digest)
    ids = np.load(ROLES / f'{d}d-w{w:02d}/reference-fullpos.u32.npy')
    checked(ROLES / f'{d}d-w{w:02d}/reference-fullpos.u32.npy', record['reference_positions_sha256'])
    data = np.empty((len(ids), 512), np.float32)
    for part, mask, offset in [('pool-20m', ids < 19344847, 0), ('pool-complement-88m', ids >= 19344847, 19344847)]:
        mm = np.load(D / part / 'clip512.f32.npy', mmap_mode='r'); data[mask] = mm[ids[mask]-offset]; del mm
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    assert np.isfinite(data).all()
    assert hashlib.sha256(memoryview(data).cast('B')).hexdigest() == record['reference_vectors_sha256']
    name = 'monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905'
    mm = np.load(S / name / 'coords.f32.npy', mmap_mode='r'); native = mm[ids].astype(np.float64); del mm
    centered = native-native.mean(0); initial = (centered/abs(centered).max()*10).astype(np.float32)
    knn = np.load(graph / 'neighbors-with-self.i32.npy')[:, :15].copy()
    dist = np.load(graph / 'cosdist-with-self.f32.npy')[:, :15].copy()
    kwargs = parameters(d, 2026101890+d*100+w, initial.copy()); kwargs['negative_sample_rate'] = 60
    tick = time.monotonic(); model = umap.UMAP(**{**kwargs, 'n_epochs': [99, 200]}, precomputed_knn=(knn.copy(), dist.copy(), None))
    final = np.asarray(model.fit_transform(data), np.float32); seconds = time.monotonic()-tick
    assert len(model.embedding_list_) == 2
    parent = np.asarray(model.embedding_list_[0], np.float32)
    np.testing.assert_array_equal(final, model.embedding_list_[1])
    assert final.shape == parent.shape == (len(ids), d) and np.isfinite(parent).all() and np.isfinite(final).all()
    np.testing.assert_array_equal(model._knn_indices, knn); np.testing.assert_array_equal(model._knn_dists, dist)
    replay_seconds = None
    if replay:
        check(); kwargs['init'] = initial.copy(); tick = time.monotonic()
        control = umap.UMAP(**kwargs, precomputed_knn=(knn.copy(), dist.copy(), None)).fit_transform(data)
        replay_seconds = time.monotonic()-tick
        np.testing.assert_array_equal(control.view(np.uint32), final.view(np.uint32))
    destination.mkdir()
    center = np.load(H / f'monet-scale-geometry/clip4m-{d}d/centers.f64.npy')[w]
    radius = np.linalg.norm(native-center, axis=1); weights = np.exp(-(radius/np.median(radius))**2)
    transforms = {}
    for label, points in [('parent100', parent), ('flat200', final)]:
        aligned, transform = similarity(points, native, weights)
        np.save(destination / f'{label}-local.f32.npy', points)
        np.save(destination / f'{label}-aligned.f64.npy', aligned); transforms[label] = transform
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'rows': len(ids),
          'fit_seconds': seconds, 'replay_seconds': replay_seconds, 'total_seconds': time.monotonic()-started,
          'n_epochs_API_argument': [99, 200], 'actual_optimizer_loops_at_snapshots': [100, 200],
          'epoch_counter_source_note': 'Frozen layouts.py saves after loop index n; index99 is100 loops. Final endpoint is appended after200 loops.',
          'parent_is_prefix_of200_epoch_schedule_not_standalone100_schedule': True,
          'flat200_bit_exact_to_scalar200_API': bool(replay),
          'negative_sample_rate': 60, 'random_state': kwargs['random_state'],
          'graph_receipt_sha256': sha(graph / 'complete.json'),
          'reference_vectors_sha256': record['reference_vectors_sha256'], 'alignment': transforms,
          'files': {p.name: sha(p) for p in destination.glob('*.npy')},
          'query_features_used_in_fit': False, 'candidate_quality_computed': False}
    write(destination / 'complete.json', result)
    del model, data, parent, final; gc.collect()
    return result


def run():
    start = time.monotonic(); plan = read(H / 'monet-parent-prefix-canary-intent-v1.json')
    write(OUT / 'contract.json', plan)
    for name, digest in read(VENDOR / 'manifest.json').items(): checked(VENDOR / name, digest)
    checked(C / 'local-window-preflight-code-v2/local_math.py', plan['local_math_sha256'])
    fixture = alignment_fixture(); records = []
    for d in [2, 3]:
        while not (GRAPHS / f'{d}d-w00/complete.json').exists():
            check(); write(OUT / 'progress.json', {'status': 'waiting_for_exact_graph', 'utc': now(), 'dimension': d})
            if (GRAPHS / 'terminal.json').exists(): assert read(GRAPHS / 'terminal.json')['status'] == 'complete'
            time.sleep(5)
        write(OUT / 'progress.json', {'status': 'qualifying_parent_prefix', 'utc': now(), 'dimension': d})
        records.append(fit(d, 0, OUT / f'{d}d-w00', True))
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'dimensions': records, 'alignment_fixture': fixture, 'candidate_quality_computed': False,
          'scope': 'Training-only API parity for efficient, compute-matched parent/child tests. No quality promotion.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
