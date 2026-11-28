"""CPU audit of a separate probe and training-only window coverage diagnostic.

This performs no t-SNE fit, no candidate promotion and no held-out tuning.
"""
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[variable] = '4'
import numpy as np
import scipy
import sklearn
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

ROOT = Path('/data/openalex-denseon/20261012T073823Z')
C = ROOT / 'research/fidelity-20261017'
OUT = C / 'hierarchical-preflight-v1'
SOURCE = C / 'training-generalization-v1'
PRIORITY = C / 'priority-code-v1'
sys.path.insert(0, str(PRIORITY))
from score_validation import map_recall


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def guard(start, stage, **details):
    available = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines()
                         if s.startswith('MemAvailable:'))) * 1024
    disk = os.statvfs(ROOT)
    if disk.f_bavail * disk.f_frsize < 150.5 * 2**30:
        raise RuntimeError('Disk reserve')
    if available < 16 * 2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 4 * 2**30:
        raise MemoryError('CPU memory guard')
    if time.monotonic() - start > 1200 or time.time() >= 1792283127:
        raise TimeoutError('Preflight elapsed limit or campaign deadline')
    write(OUT / 'progress.json', {'status': stage, 'pid': os.getpid(),
          'updated_utc': now(), 'seconds': time.monotonic() - start, **details})


def witnesses(ref, query, offsets, indices, mass, values, budgets):
    ref = np.asarray(ref, dtype=np.float64)
    chosen = sorted(set([i for i in [0, 1, 271, 511, 4999] if i < len(query)] +
                        np.flatnonzero(np.any(abs(values * 15 - np.rint(values * 15)) > 1e-10,
                                              axis=1))[:4].tolist()))
    for q in chosen:
        distances = np.linalg.norm(ref - np.asarray(query[q], dtype=np.float64), axis=1)
        ordered = np.sort(distances)
        a, b = int(offsets[q]), int(offsets[q + 1])
        for col, budget in enumerate(budgets):
            radius = ordered[budget - 1]
            eps = 8 * np.finfo(np.float64).eps * max(1., radius)
            inside = distances <= radius - eps
            boundary = (distances > radius - eps) & (distances <= radius + eps)
            weight = inside[indices[a:b]].astype(float)
            weight += boundary[indices[a:b]] * (budget - inside.sum()) / boundary.sum()
            np.testing.assert_allclose(values[q, col], mass[a:b] @ weight / 15, atol=1e-14, rtol=0)
    return {'status': 'passed', 'queries': chosen, 'references': len(ref), 'budgets': budgets}


def audit_probe(plan, start):
    truth_path = ROOT / 'validation/source-truth'
    truth_receipt = read(truth_path / 'complete.json')
    assert truth_receipt['status'] == 'complete' and not truth_receipt['final_test_queries_used']
    truth = [np.load(truth_path / n) for n in
             ['offsets.u64.npy', 'reference_indices.u32.npy', 'mass.f64.npy']]
    for name in ['offsets.u64.npy', 'reference_indices.u32.npy', 'mass.f64.npy']:
        assert sha(truth_path / name) == truth_receipt['files'][name]['sha256']
    assert len(truth[0]) == 5001 and truth[1].max() < 250000
    results = {}
    for name, binding in plan['probe_maps'].items():
        guard(start, 'auditing_saved_probe', endpoint=name)
        points = np.load(binding['path'])
        assert points.shape == (255000, 2) and np.isfinite(points).all()
        values, ties = map_recall(points[:250000], points[250000:], *truth, 15, [15, 250, 2000])
        witness = witnesses(points[:250000], points[250000:], *truth, values, [15, 250, 2000])
        np.save(OUT / f'probe-{name}-recall.f64.npy', values)
        result = {'recall': values.mean(axis=0).tolist(), 'boundary_ties': ties,
                  'exhaustive_witnesses': witness, 'coordinate_sha256': binding['sha256'],
                  'reported_recall': binding['reported_recall'],
                  'saved_fp32_minus_reported_float64': (values.mean(axis=0) - binding['reported_recall']).tolist(),
                  'recall_sha256': sha(OUT / f'probe-{name}-recall.f64.npy')}
        if name == 'native':
            old = np.load(C / 'anneal/cosine-2d/u0200000/recall.f64.npy')
            # The anneal scorer uses the campaign's eight original-panel budgets.
            np.testing.assert_array_equal(values, old[:, [0, 4, 7]])
            result['previous_native_recall_reproduced_exactly'] = True
        results[name] = result
    result = {'status': 'complete', 'scope': 'independent rescoring of saved FP32 arrays; not fit reproduction',
              'results': results, 'source_truth_sha256': sha(truth_path / 'complete.json'),
              'code_inspection': plan['probe_code_inspection'],
              'saved_float64_coordinates_unavailable': True,
              'provider_or_campaign_incumbent_promotion': False,
              'final_test_queries_used': False}
    write(OUT / 'sideprobe-audit.json', result)


def membership(windows, points, centers):
    count = np.zeros(len(points), dtype=np.uint16)
    owner = np.full(len(points), -1, dtype=np.int16)
    best = np.full(len(points), np.inf)
    bits = np.zeros((len(points), 2), dtype=np.uint64)
    for k, ids in enumerate(windows):
        count[ids] += 1
        bits[ids, k // 64] |= np.uint64(1) << np.uint64(k % 64)
        distance = np.einsum('ij,ij->i', points[ids] - centers[k], points[ids] - centers[k])
        improve = distance < best[ids]
        owner[ids[improve]] = k
        best[ids[improve]] = distance[improve]
    return count, owner, bits


def training_coverage(plan, start):
    rows = np.load(ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy')
    selected = np.load(SOURCE / 'training_query_indices.u32.npy')
    # Never load the development half of these role/truth arrays.
    offsets = np.array(np.load(SOURCE / 'offsets.u64.npy', mmap_mode='r')[:513])
    indices = np.array(np.load(SOURCE / 'truth_indices.u32.npy', mmap_mode='r')[:int(offsets[-1])])
    mass = np.array(np.load(SOURCE / 'truth_mass.f64.npy', mmap_mode='r')[:int(offsets[-1])])
    qrows = np.array(np.load(SOURCE / 'query_store_rows.u32.npy', mmap_mode='r')[:512])
    reference_rows = np.load(SOURCE / 'reference_store_rows.u32.npy')
    mask = np.ones(len(rows), dtype=bool)
    mask[selected] = False
    ref_anchor = np.flatnonzero(mask)
    np.testing.assert_array_equal(rows[selected], qrows)
    np.testing.assert_array_equal(rows[mask], reference_rows)
    assert len(rows) == 2000000 and len(np.unique(rows)) == len(rows) and rows.min() >= 260000
    assert len(selected) == 512 and indices.max() < len(ref_anchor)
    np.testing.assert_allclose(np.add.reduceat(mass, offsets[:-1].astype(int)), 15, atol=1e-12, rtol=0)
    nn_anchors = ref_anchor[indices]
    dims = {}
    for dimension in [2, 3]:
        guard(start, 'training_only_centers', dimension=dimension)
        points = np.asarray(np.load(SOURCE / f'native-{dimension}d-training.f32.npy'), dtype=np.float64)
        assert points.shape == (2000000, dimension) and np.isfinite(points).all()
        kmeans = MiniBatchKMeans(n_clusters=128, random_state=0, n_init=3,
                                batch_size=8192, max_iter=100, max_no_improvement=10,
                                reassignment_ratio=.01, tol=0., init='k-means++')
        centers = kmeans.fit(points).cluster_centers_
        np.save(OUT / f'centers-{dimension}d.f64.npy', centers)
        tree = cKDTree(points)
        max_window = max(plan['window_sizes'])
        windows = np.empty((128, max_window), dtype=np.uint32)
        boundary = []
        for k, center in enumerate(centers):
            radius = float(tree.query(center, k=[max_window], workers=4)[0][0])
            eps = 8 * np.finfo(np.float64).eps * max(1., radius)
            ids = np.asarray(tree.query_ball_point(center, radius + eps), dtype=np.int64)
            distances = np.linalg.norm(points[ids] - center, axis=1)
            order = np.lexsort((ids, distances))
            windows[k] = ids[order[:max_window]]
            assert len(ids) >= max_window
            if k in [0, 64, 127]:
                exhaustive = np.linalg.norm(points - center, axis=1)
                expected = np.lexsort((np.arange(len(points)), exhaustive))[:max_window]
                np.testing.assert_array_equal(windows[k], expected)
            for size in plan['window_sizes']:
                r = distances[order[size - 1]]
                tolerance = 8 * np.finfo(np.float64).eps * max(1., r)
                boundary.append({'center': k, 'size': size,
                                 'tie_members': int(np.count_nonzero(abs(distances - r) <= tolerance))})
            if k % 16 == 0:
                guard(start, 'training_only_windows', dimension=dimension, centers_done=k + 1)
        np.save(OUT / f'windows-{dimension}d.u32.npy', windows)
        map_values, ties = map_recall(points[mask], points[selected], offsets, indices, mass,
                                     15, plan['window_sizes'])
        map_witness = witnesses(points[mask], points[selected], offsets, indices, mass,
                                map_values, plan['window_sizes'])
        np.save(OUT / f'training-map-radius-{dimension}d.f64.npy', map_values)
        sizes = {}
        for size in plan['window_sizes']:
            guard(start, 'training_only_membership', dimension=dimension, window_size=size)
            chosen_windows = windows[:, :size]
            count, owner, bits = membership(chosen_windows, points, centers)
            values = np.zeros((512, 4), dtype=np.float64)
            for qi, q in enumerate(selected):
                a, b = int(offsets[qi]), int(offsets[qi + 1])
                nn = nn_anchors[a:b]
                shared = np.any((bits[nn] & bits[q]) != 0, axis=1)
                same_owner = (owner[q] >= 0) & (owner[nn] == owner[q])
                in_owner = np.zeros(len(nn), dtype=bool)
                if owner[q] >= 0:
                    group, shift = divmod(int(owner[q]), 64)
                    in_owner = ((bits[nn, group] >> np.uint64(shift)) & np.uint64(1)).astype(bool)
                seam = in_owner & ~same_owner
                values[qi] = [mass[a:b] @ condition / 15 for condition in [shared, in_owner, same_owner, seam]]
                if qi in [0, 1, 271, 511]:
                    # Independent, slow set-membership witnesses for the bitset/owner logic.
                    q_windows = [set(w.tolist()) for w in chosen_windows if q in w]
                    oracle_shared = [any(int(n) in w for w in q_windows) for n in nn]
                    np.testing.assert_array_equal(shared, oracle_shared)
                    oracle_owner = set(chosen_windows[owner[q]].tolist()) if owner[q] >= 0 else set()
                    np.testing.assert_array_equal(in_owner, [int(n) in oracle_owner for n in nn])
            assert np.all(values[:, 1] <= values[:, 0] + 1e-12)
            # If two points choose the same window, both belong to that window.
            assert np.all(values[:, 2] <= values[:, 1] + 1e-12)
            np.testing.assert_allclose(values[:, 1] - values[:, 2], values[:, 3], atol=1e-15, rtol=0)
            np.save(OUT / f'coverage-{dimension}d-m{size}.f64.npy', values)
            sizes[str(size)] = {
                'all_training_anchor_coverage': float(np.mean(count > 0)),
                'all_training_anchor_overlap_fraction': float(np.mean(count > 1)),
                'membership_count_quantiles_0_10_50_90_100': np.quantile(count, [0, .1, .5, .9, 1]).tolist(),
                'training_query_coverage': float(np.mean(count[selected] > 0)),
                'source_mass_means': dict(zip(plan['coverage_columns'], values.mean(axis=0).tolist())),
                'source_mass_quantiles_10_50_90': np.quantile(values, [.1, .5, .9], axis=0).tolist(),
                'mean_training_query_centered_map_recall': float(map_values[:, plan['window_sizes'].index(size)].mean()),
                'covered_query_count': int(np.count_nonzero(count[selected])),
                'covered_query_source_mass_means': values[count[selected] > 0].mean(axis=0).tolist(),
                'slow_membership_witnesses': [0, 1, 271, 511],
                'per_query_sha256': sha(OUT / f'coverage-{dimension}d-m{size}.f64.npy')}
            del count, owner, bits
        dims[str(dimension)] = {'windows': sizes, 'center_inertia': float(kmeans.inertia_),
                                'kmeans_steps': int(kmeans.n_steps_), 'window_boundary_ties': boundary,
                                'exhaustive_window_witness_centers': [0, 64, 127],
                                'map_ties': ties, 'map_witnesses': map_witness,
                                'center_sha256': sha(OUT / f'centers-{dimension}d.f64.npy'),
                                'windows_sha256': sha(OUT / f'windows-{dimension}d.u32.npy')}
        del points, tree, kmeans, windows
        gc.collect()
    write(OUT / 'training-coverage.json', {'status': 'complete', 'dimensions': dims,
          'training_queries': 512, 'reference_training_anchors': 1999488,
          'centers_fit_on_training_anchors_only': True, 'development_quality_used': False,
          'no_new_layout_fitted': True, 'no_hyperparameters_selected': True,
          'interpretation': 'co-window opportunities and seam exposure, not a mathematical ceiling on final-map recall',
          'final_test_queries_used': False})


def run():
    start = time.monotonic()
    if any((OUT / name).exists() for name in ['sideprobe-audit.json', 'training-coverage.json', 'terminal.json']):
        raise FileExistsError('Preserve existing attempt')
    plan = read(OUT / 'contract.json')
    execution = read(OUT / 'execution.json')
    assert sha(OUT / 'contract.json') == execution['contract_sha256']
    assert sha(Path(__file__)) == execution['worker_sha256']
    for filename, expected in plan['input_sha256'].items():
        assert sha(filename) == expected, filename
    assert sha(PRIORITY / 'manifest.json') == plan['scoring_manifest_sha256']
    for name, expected in read(PRIORITY / 'manifest.json').items():
        assert sha(PRIORITY / name) == expected, name
    guard(start, 'qualified_inputs')
    with threadpool_limits(limits=4):
        audit_probe(plan, start)
        training_coverage(plan, start)
    for filename, expected in plan['input_sha256'].items():
        assert sha(filename) == expected, filename
    guard(start, 'complete')
    write(OUT / 'terminal.json', {'status': 'complete', 'pid': os.getpid(), 'finished_utc': now(),
          'seconds': time.monotonic() - start, 'worker_sha256': sha(Path(__file__)),
          'contract_sha256': execution['contract_sha256'],
          'sideprobe_audit_sha256': sha(OUT / 'sideprobe-audit.json'),
          'training_coverage_sha256': sha(OUT / 'training-coverage.json'),
          'versions': {'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__},
          'maximum_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 2**30,
          'GPU_claimed': False, 'final_test_queries_used': False})


if __name__ == '__main__':
    try:
        run()
    except Exception as error:
        if not (OUT / 'terminal.json').exists():
            write(OUT / 'terminal.json', {'status': 'failed', 'pid': os.getpid(),
                  'finished_utc': now(), 'error': repr(error), 'final_test_queries_used': False})
        raise
