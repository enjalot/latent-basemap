"""Training-graph containment and full-map density, without quality selection."""
import gc
import os
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, guard, sha

OUT = H / 'monet-scale-geometry'
S = Path('/data/latent-basemap/sandbox')
D = Path('/data2/monet')
SIZES = [10000, 50000, 200000]


def row_header(p):
    a = np.load(p, mmap_mode='r')
    s = p.stat()
    return {'path': str(p), 'shape': list(a.shape), 'dtype': str(a.dtype),
            'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns, 'inode': s.st_ino}


def source_containment(window, core, graph):
    credit = []
    counts = []
    for q in core:
        neighbors = np.asarray(graph[q]).astype(np.int64)
        neighbors = np.unique(neighbors[(neighbors >= 0) & (neighbors != q)])
        counts.append(len(neighbors))
        assert len(neighbors) >= 14
        credit.append(float(np.isin(neighbors, window).mean()))
    return {'mean': float(np.mean(credit)), 'p10': float(np.quantile(credit, .1)),
            'queries': len(core), 'stored_nonself_k_min': min(counts), 'stored_nonself_k_max': max(counts)}


def training_geometry(label, dim, model_root, ids_path, n):
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))
    tick = time.monotonic()
    folder = OUT / f'{label}-{dim}d'; folder.mkdir()
    coords_path = model_root / 'champion-bs16k/coordinates.npy'
    graph_root = S / ('monet-random-clip-4m' if label == 'clip4m' else 'monet-random-dino-12m-pca768')
    graph_path = graph_root / 'knn_indices.npy'
    coords = np.load(coords_path, mmap_mode='r')
    graph = np.load(graph_path, mmap_mode='r')
    source_ids = np.load(ids_path, mmap_mode='r')
    assert coords.shape == (n, dim) and graph.shape[0] == n and len(source_ids) == n
    rng = np.random.default_rng(2026101861 + dim)
    sample = np.sort(rng.choice(n, 100000, replace=False))
    assert np.isfinite(coords[sample]).all()
    with threadpool_limits(limits=8):
        km = MiniBatchKMeans(n_clusters=64, random_state=20261018, n_init=3,
                            batch_size=8192).fit(np.asarray(coords[sample], np.float64))
    all_centers = km.cluster_centers_
    centers = all_centers[np.arange(0, 64, 4)]
    tree = cKDTree(coords, leafsize=64, compact_nodes=False, balanced_tree=False)
    distances, windows = tree.query(centers, k=max(SIZES), workers=8)
    assert np.isfinite(distances).all() and windows.min() >= 0 and windows.max() < n
    np.save(folder / 'centers.f64.npy', centers)
    np.save(folder / 'all_centers.f64.npy', all_centers)
    np.save(folder / 'windows200k.u32.npy', windows.astype(np.uint32))
    np.save(folder / 'center_seed_training_rows.u32.npy', sample.astype(np.uint32))
    rows = []
    for k, window in enumerate(windows):
        # Fixed core witnesses for all window sizes; none is a held-out query.
        core = np.sort(rng.choice(window[:5000], 128, replace=False))
        for size in SIZES:
            record = source_containment(window[:size], core, graph)
            record.update(center=k, size=size, native_radius=float(distances[k, size-1]))
            rows.append(record)
    result = {'status': 'complete', 'utc': now(), 'label': label, 'dimension': dim,
              'training_rows': n, 'seconds': time.monotonic() - tick,
              'input_headers': [row_header(p) for p in [coords_path, graph_path, ids_path]],
              'model_summary_sha256': sha(model_root / 'champion-bs16k/summary.json'),
              'graph_accuracy_requalified': False,
              'metric': 'fraction of stored nonself source-graph edges inside each map window',
              'not_a_global_recall_bound': True, 'heldout_quality_claim': False,
              'cohort': 'training-anchor core witnesses only', 'records': rows,
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}}
    write(folder / 'training-summary.json', result)
    print(f'{label} {dim}D training geometry complete in {result["seconds"]:.1f}s', flush=True)
    del tree, coords, graph, source_ids; gc.collect()
    return result, centers, distances[:, np.asarray(SIZES) - 1]


def full_clip_density(dim, centers, training_radii):
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))
    tick = time.monotonic()
    path = S / ('monet-clip-fullcorpus-proj-4m-20260905' if dim == 2 else
                'monet-clip-fullcorpus-proj-4m-3d-20260905')
    manifest = read(path / 'manifest.json')
    coords = np.load(path / 'coords.f32.npy', mmap_mode='r')
    assert coords.shape == (103816750, dim) and manifest['n_rows'] == 103816750 and manifest['dim'] == dim
    folder = OUT / f'clip4m-{dim}d'
    write(OUT / 'progress.json', {'status': 'building_full_map_tree', 'utc': now(), 'dimension': dim,
                                 'rows': len(coords), 'training_derived_centers': True})
    tree_tick = time.monotonic()
    tree = cKDTree(coords, leafsize=64, compact_nodes=False, balanced_tree=False)
    build_seconds = time.monotonic() - tree_tick
    counts = np.stack([tree.query_ball_point(centers, training_radii[:, col],
                                           workers=8, return_length=True) for col in range(3)], axis=1)
    distances, neighbors = tree.query(centers, k=50000, workers=8)
    assert np.isfinite(distances).all()
    np.save(folder / 'full103m-nearest50k.u32.npy', neighbors.astype(np.uint32))
    np.save(folder / 'full103m-counts_at_training_radii.u32.npy', counts.astype(np.uint32))
    np.save(folder / 'full103m-radius50k.f64.npy', distances[:, -1])
    train_ids = np.load(D / 'random-clip-4m/pool_pos.npy', mmap_mode='r')
    train_coords = np.load(S / ('monet-random-clip-4m' + ('-3d' if dim == 3 else '')) /
                           'champion-bs16k/coordinates.npy', mmap_mode='r')
    rng = np.random.default_rng(2026101870 + dim)
    witness = np.sort(rng.choice(4000000, 1024, replace=False))
    difference = np.abs(np.asarray(coords[train_ids[witness]], np.float64) - train_coords[witness]).max()
    result = {'status': 'complete', 'utc': now(), 'dimension': dim, 'rows': len(coords),
              'seconds': time.monotonic() - tick, 'tree_build_seconds': build_seconds,
              'manifest_sha256': sha(path / 'manifest.json'), 'input_header': row_header(path / 'coords.f32.npy'),
              'training_radius_sizes': SIZES, 'full_counts': counts.tolist(),
              'full_radius50k': distances[:, -1].tolist(),
              'full_to_training_radius50k': (distances[:, -1] / training_radii[:, 1]).tolist(),
              'training_to_full_coordinate_witness_max_abs_difference': float(difference),
              'stored_window_role': 'Geometry-only unfiltered full-corpus positions. Exclude reserved/test/query roles and bind representation before fitting.',
              'full_corpus_graph_exists_claimed': False, 'source_graph_search_performed': False,
              'heldout_quality_claim': False,
              'files': {p.name: sha(p) for p in folder.glob('full103m-*.npy')}}
    write(folder / 'full-density-summary.json', result)
    print(f'CLIP {dim}D full-density geometry complete in {result["seconds"]:.1f}s', flush=True)
    del tree, coords; gc.collect()
    return result


def run():
    started = time.monotonic()
    records = []
    for dim in [2, 3]:
        name = 'monet-random-clip-4m' + ('-3d' if dim == 3 else '')
        result, centers, radii = training_geometry('clip4m', dim, S / name, D / 'random-clip-4m/pool_pos.npy', 4000000)
        full = full_clip_density(dim, centers, radii)
        records.append({'training': result, 'full_map': full})
    for dim in [2, 3]:
        name = 'monet-random-dino-12m-pca768' + ('-3d' if dim == 3 else '')
        result, _, _ = training_geometry('dino12m-pca768', dim, S / name, D / 'random-dino-12m/full_pos.npy', 12000000)
        records.append({'training': result})
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic() - started,
          'results': records, 'full_graph_claim': False, 'quality_claim': False,
          'final_test_queries_scored': False, 'new_fit_performed': False,
          'next_gate': 'Qualify local graph/role identities and registered local fitting comparisons using these density measurements.'})


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
