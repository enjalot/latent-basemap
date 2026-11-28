"""One-million-region range/strength factorial and matched full-context blocks."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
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

OUT = H/'monet-scale-fits1m-v1'
GRAPH = H/'monet-scale-graphs1m-v1'
S = Path('/data/latent-basemap/sandbox')


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def region(spec):
    with threadpool_limits(limits=4): return region_impl(*spec)


def region_impl(d, w):
    started = time.monotonic(); key = f'{d}d-w{w:02d}'; graph_root = GRAPH/key
    while not (graph_root/'complete.json').exists():
        check()
        if (GRAPH/'terminal.json').exists(): assert read(GRAPH/'terminal.json')['status'] == 'complete'
        time.sleep(5)
    gr = read(graph_root/'complete.json'); assert gr['training_admitted'] and gr['graph_gate_passed']
    for name, digest in gr['files'].items(): checked(graph_root/name, digest)
    folder = OUT/key; folder.mkdir(); ids = np.load(graph_root/'reference-fullpos.u32.npy'); n = len(ids)
    assert 999000 <= n <= 1000000
    name = 'monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905'
    mm = np.load(S/name/'coords.f32.npy', mmap_mode='r'); native = mm[ids].astype(np.float64); del mm
    centered = native-native.mean(0); initial = (centered/abs(centered).max()*10).astype(np.float32)
    knn = np.load(graph_root/'neighbors-with-self.i32.npy')[:, :15].copy()
    dist = np.load(graph_root/'cosdist-with-self.f32.npy')[:, :15].copy()
    seed = 2026101952+d*100+w
    center = np.load(H/f'monet-scale-geometry/clip4m-{d}d/centers.f64.npy')[w]
    radius = np.linalg.norm(native-center, axis=1); weights = np.exp(-(radius/np.median(radius))**2)
    cases = {}; parent = None; transform = None
    for case, options in [('full200', {'negative_selection_range': n, 'negative_sample_scale': 1., 'negative_sample_scale_adaptation_samples': 0}),
                           ('default200', {'negative_selection_range': 200000, 'negative_sample_scale': None, 'negative_sample_scale_adaptation_samples': 128})]:
        check(); tick = time.monotonic(); kwargs = parameters(d, seed, initial.copy()); kwargs.update(negative_sample_rate=60)
        model = umap.UMAP(**{**kwargs, **options, 'n_epochs': [99, 200]}, precomputed_knn=(knn.copy(), dist.copy(), None))
        final = model.fit_transform(np.zeros((n, 1), np.float32))
        np.testing.assert_array_equal(final, model.embedding_list_[1])
        np.testing.assert_array_equal(model._knn_indices, knn); np.testing.assert_array_equal(model._knn_dists, dist)
        aligned, a = similarity(final, native, weights)
        np.save(folder/f'{case}-local.f32.npy', final); np.save(folder/f'{case}-aligned.f64.npy', aligned)
        cases[case] = {'alignment': a, 'seconds': time.monotonic()-tick, 'total_row_epochs': 200*n, 'optimizer_controls': options}
        if case == 'full200':
            parent = model.embedding_list_[0].copy(); parent_aligned, transform = similarity(parent, native, weights)
            np.save(folder/'parent100-local.f32.npy', parent); np.save(folder/'parent100-aligned.f64.npy', parent_aligned)
            cases['parent100'] = {'alignment': transform, 'total_row_epochs': 100*n, 'prefix_of': 'full200'}
        else: np.save(folder/'default-parent100-local.f32.npy', model.embedding_list_[0])
        write(folder/'progress.json', {'status': 'fitting1M_controls', 'utc': now(), 'completed_case': case, 'seconds': time.monotonic()-started})
        del model, final, aligned; gc.collect()
    graph, _, _ = fuzzy_graph(knn, dist, seed)
    parity = None
    if w == 0:
        whole, _ = continue_layout(parent, graph, 3, seed+70000, None, check, negative_range=n, negative_scale=1., adaptation_samples=0)
        core, _ = continue_core(parent, graph, np.arange(n, dtype=np.int32), 3, seed+70000, check, negative_range=n, negative_scale=1., adaptation_samples=0)
        np.testing.assert_array_equal(whole, core); parity = True; del whole, core
    kmeans = KMeans(n_clusters=4, n_init=10, random_state=2026101953+d*100+w).fit(parent.astype(np.float64))
    owner = kmeans.labels_.astype(np.int8); cores = [np.flatnonzero(owner == j).astype(np.int32) for j in range(4)]
    assert min(len(c) for c in cores) > 1024
    np.testing.assert_array_equal(np.sort(np.concatenate(cores)), np.arange(n))
    np.save(folder/'complete-owner.i8.npy', owner); np.save(folder/'centers-raw.f64.npy', kmeans.cluster_centers_)
    correction = (200000/n)**.75
    for case, negative_range, scale in [('full_unit', n, 1.), ('full_corrected', n, correction),
                                       ('local_unit', 200000, 1.), ('local_corrected', 200000, correction)]:
        check(); points, record = continue_layout(parent, graph, 100, seed+50000, None, check,
            negative_range=negative_range, negative_scale=scale, adaptation_samples=0)
        np.save(folder/f'{case}-local.f32.npy', points); np.save(folder/f'{case}-aligned.f64.npy', align(points, transform))
        cases[case] = {'alignment': transform, 'total_row_epochs': 200*n, 'continuation': record, 'seed': seed+50000}
        write(folder/'progress.json', {'status': 'fitting1M_controls', 'utc': now(), 'completed_case': case, 'seconds': time.monotonic()-started})
    blocked = parent.copy(); parts = []
    for j, core in enumerate(cores):
        points, record = continue_core(parent, graph, core, 100, seed+50000+10000*j, check,
            negative_range=n, negative_scale=1., adaptation_samples=0)
        np.save(folder/f'block_full_unit-core{j}.f32.npy', points); blocked[core] = points
        record.update(child=j, seed=seed+50000+10000*j); parts.append(record)
    assert sum(r['directed_core_edges'] for r in parts) == parts[0]['parent_directed_edges']
    assert sum(r['core_row_epochs'] for r in parts) == 100*n
    np.save(folder/'block_full_unit-local.f32.npy', blocked); np.save(folder/'block_full_unit-aligned.f64.npy', align(blocked, transform))
    cases['block_full_unit'] = {'alignment': transform, 'total_row_epochs': 200*n, 'cores': parts,
                               'allN_rows_owned_once': True, 'all_parent_graph_and_negative_context': True}
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'rows': n,
              'seconds': time.monotonic()-started, 'cases': cases, 'fit_seed': seed, 'negative_correction': correction,
              'actual1M_allcore_whole_3epoch_bitexact': parity, 'graph_receipt_sha256': sha(graph_root/'complete.json'),
              'source_vector_sha256_from_qualified_graph': gr['reference_vectors_sha256'],
              'source_features_not_reloaded_for_graphonly_fit': True, 'actual_prefix_loops': [100, 200],
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'candidate_quality_computed': False,
              'query_features_used_in_fit': False}
    write(folder/'complete.json', result); return result


def run():
    started = time.monotonic(); plan = read(H/'monet-scale-fit1m-intent-v1.json'); write(OUT/'contract.json', plan)
    # Wait for the eight-CPU score study to release its worker group before adding twelve CPUs.
    dependency = H/'monet-free-zoom-scores-v1'
    while not (dependency/'terminal.json').exists():
        check(); write(OUT/'progress.json', {'status': 'waiting_for_freezoom_CPU_exit', 'utc': now()}); time.sleep(5)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name in ['monet-scale-optimizer-canary-v1', 'monet-graph-only-canary-v1']:
        assert read(H/name/'summary.json')['qualification_passed'] and read(H/name/'terminal.json')['status'] == 'complete'
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    headers = read(H/'monet-regional-roles-v1/summary.json')['map_headers']
    for row in headers: assert header(Path(row['path'])) == row
    records = []
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(region, (d, w)) for d in [2, 3] for w in [0, 4, 8, 12]]
        for future in as_completed(futures):
            records.append(future.result())
            write(OUT/'progress.json', {'status': 'fitting1M_range_strength_and_block_controls', 'utc': now(),
                  'completed_regions': len(records), 'total_regions': 8, 'seconds': time.monotonic()-started})
    for row in headers: assert header(Path(row['path'])) == row
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'regions': sorted(records, key=lambda r: (r['dimension'], r['window'])), 'candidate_quality_computed': False,
          'scope': 'Eight1Mregionalpilots,bothdimensions. Publicdefaultvsfull-rangefits;commonfullrangeparent100with2x2range/strengthcontinuationfactorialandmatchedblock100. Allfinalarms200Nrowepochs;noqueryfeaturesfit. GraphonlyAPIqualifiedonactual200Kbothdims.'})


if __name__ == '__main__': run()
