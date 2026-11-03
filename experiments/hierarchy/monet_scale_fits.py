"""Native-to-200K layouts and matched complete-context block refinement."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import mmap
import multiprocessing as mp
import os
from pathlib import Path
import time
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_fit_canary import VENDOR, umap, parameters, similarity
from monet_pinned_core import fuzzy_graph, continue_layout, align
from monet_full_context_core import continue_core
from monet_roles import header

OUT = H/'monet-scale-fits200k-v1'
GRAPHS = H/'monet-scale-graphs200k-v1'
S = Path('/data/latent-basemap/sandbox')
D = Path('/data2/monet')


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def region(spec):
    with threadpool_limits(limits=4): return region_impl(*spec)


def region_impl(d, w):
    started = time.monotonic(); key = f'{d}d-w{w:02d}'; graph = GRAPHS/key
    while not (graph/'complete.json').exists():
        check()
        if (GRAPHS/'terminal.json').exists(): assert read(GRAPHS/'terminal.json')['status'] == 'complete'
        time.sleep(5)
    check(); gr = read(graph/'complete.json')
    assert gr['status'] == 'complete' and gr['training_admitted'] and gr['graph_gate_passed']
    for name, digest in gr['files'].items(): checked(graph/name, digest)
    folder = OUT/key; folder.mkdir(); ids = np.load(graph/'reference-fullpos.u32.npy'); n = len(ids)
    assert n <= 200000 and n >= 199800
    data = np.empty((n, 512), np.float32)
    for part, mask, offset in [('pool-20m', ids < 19344847, 0), ('pool-complement-88m', ids >= 19344847, 19344847)]:
        mm = np.load(D/part/'clip512.f32.npy', mmap_mode='r'); data[mask] = mm[ids[mask]-offset]
        mm._mmap.madvise(mmap.MADV_DONTNEED); del mm
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    assert hashlib.sha256(memoryview(data).cast('B')).hexdigest() == gr['reference_vectors_sha256']
    name = 'monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905'
    mm = np.load(S/name/'coords.f32.npy', mmap_mode='r'); native = mm[ids].astype(np.float64); del mm
    centered = native-native.mean(0); initial = (centered/abs(centered).max()*10).astype(np.float32)
    knn = np.load(graph/'neighbors-with-self.i32.npy')[:, :15].copy()
    dist = np.load(graph/'cosdist-with-self.f32.npy')[:, :15].copy()
    seed = 2026101946+d*100+w
    kwargs = parameters(d, seed, initial.copy()); kwargs['negative_sample_rate'] = 60
    tick = time.monotonic(); model = umap.UMAP(**{**kwargs, 'n_epochs': [99, 200]}, precomputed_knn=(knn.copy(), dist.copy(), None))
    final = np.asarray(model.fit_transform(data), np.float32); fit_seconds = time.monotonic()-tick
    assert len(model.embedding_list_) == 2
    parent = np.asarray(model.embedding_list_[0], np.float32)
    np.testing.assert_array_equal(final, model.embedding_list_[1]); assert np.isfinite(final).all()
    np.testing.assert_array_equal(model._knn_indices, knn); np.testing.assert_array_equal(model._knn_dists, dist)
    replay_seconds = None
    if d == 2 and w == 0:
        check(); tick = time.monotonic(); kwargs['init'] = initial.copy()
        replay = umap.UMAP(**kwargs, precomputed_knn=(knn.copy(), dist.copy(), None)).fit_transform(data)
        np.testing.assert_array_equal(replay, final); replay_seconds = time.monotonic()-tick
        del replay
    center = np.load(H/f'monet-scale-geometry/clip4m-{d}d/centers.f64.npy')[w]
    radius = np.linalg.norm(native-center, axis=1); weights = np.exp(-(radius/np.median(radius))**2)
    cases = {}; transform = None
    for case, points in [('parent100', parent), ('flat200', final)]:
        aligned, a = similarity(points, native, weights)
        np.save(folder/f'{case}-local.f32.npy', points); np.save(folder/f'{case}-aligned.f64.npy', aligned)
        cases[case] = {'alignment': a, 'actual_epochs': 100 if case == 'parent100' else 200,
                       'total_row_epochs': (100 if case == 'parent100' else 200)*n}
        if case == 'parent100': transform = a
    del model, final, data; gc.collect(); check()
    kmeans = KMeans(n_clusters=4, n_init=10, random_state=2026101947+d*100+w).fit(parent.astype(np.float64))
    owner = kmeans.labels_.astype(np.int8); cores = [np.flatnonzero(owner == j).astype(np.int32) for j in range(4)]
    assert min(len(c) for c in cores) > 1024
    np.testing.assert_array_equal(np.sort(np.concatenate(cores)), np.arange(n))
    np.save(folder/'complete-owner.i8.npy', owner); np.save(folder/'centers-raw.f64.npy', kmeans.cluster_centers_)
    fuzzy, _, _ = fuzzy_graph(knn, dist, seed)
    continued, cr = continue_layout(parent, fuzzy, 100, seed+50000, None, check)
    np.save(folder/'whole100-local.f32.npy', continued); np.save(folder/'whole100-aligned.f64.npy', align(continued, transform))
    cases['whole100'] = {'alignment': transform, 'total_row_epochs': 200*n, 'continuation': cr, 'seed': seed+50000}
    del continued
    blocked = parent.copy(); parts = []
    for j, core in enumerate(cores):
        points, cr = continue_core(parent, fuzzy, core, 100, seed+50000+10000*j, check)
        np.save(folder/f'block100-core{j}.f32.npy', points); blocked[core] = points
        cr.update(child=j, seed=seed+50000+10000*j); parts.append(cr)
    assert sum(r['directed_core_edges'] for r in parts) == parts[0]['parent_directed_edges']
    assert sum(r['core_row_epochs'] for r in parts) == 100*n
    np.save(folder/'block100-local.f32.npy', blocked); np.save(folder/'block100-aligned.f64.npy', align(blocked, transform))
    cases['block100'] = {'alignment': transform, 'total_row_epochs': 200*n, 'cores': parts,
                         'allN_rows_owned_once': True, 'full_parent_context_fixed_between_all4cores': True}
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'rows': n,
              'seconds': time.monotonic()-started, 'prefix_and_flat200_fit_seconds': fit_seconds,
              'scalar200_replay_seconds': replay_seconds, 'scalar200_replay_bitexact': replay_seconds is not None,
              'graph_receipt_sha256': sha(graph/'complete.json'), 'reference_vectors_sha256': gr['reference_vectors_sha256'],
              'n_epochs_API_argument': [99, 200], 'actual_optimizer_loops_at_snapshots': [100, 200],
              'cases': cases, 'fit_seed': seed, 'negative_sample_rate': 60, 'negative_selection_range': 200000,
              'negative_context_is_full_population': True, 'files': {p.name: sha(p) for p in folder.glob('*.npy')},
              'query_features_used_in_fit': False, 'candidate_quality_computed': False}
    write(folder/'complete.json', result); return result


def run():
    started = time.monotonic(); plan = read(H/'monet-scale-fit200k-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    headers = read(H/'monet-regional-roles-v1/summary.json')['source_headers']+read(H/'monet-regional-roles-v1/summary.json')['map_headers']
    for row in headers: assert header(Path(row['path'])) == row
    records = []
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(region, (d, w)) for d in [2, 3] for w in [0, 4, 8, 12]]
        for future in as_completed(futures):
            records.append(future.result())
            write(OUT/'progress.json', {'status': 'fitting200K_scale_controls_and_blocks', 'utc': now(),
                  'completed_regions': len(records), 'total_regions': 8, 'seconds': time.monotonic()-started})
    for row in headers: assert header(Path(row['path'])) == row
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'regions': sorted(records, key=lambda r: (r['dimension'], r['window'])),
          'same200N_row_epoch_budget_per_final_arm': True, 'candidate_quality_computed': False,
          'scope': 'Fourfixedregionsperdimension at200K;flat200,parent100pluswhole100,parent100plusfullcontextblock100. Completequery/vector/graph qualification is upstream. Scale pilot, not a confirmation or corpus sample.'})


if __name__ == '__main__': run()
