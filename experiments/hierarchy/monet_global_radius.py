"""Coverage of exact global source truth versus geometric context population.

Two context centers: the fixed regional center and the unseen point's native
coordinates. This is a coverage diagnostic, never a fitted-map rank score.
"""
import gc
import os
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_roles import header

OUT = H/'monet-global-radius-v1'
SOURCE = H/'monet-global-coverage-v1'
S = Path('/data/latent-basemap/sandbox')
SIZES = np.array([50000, 200000, 1000000, 2000000, 4000000, 12000000])


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def run():
    started = time.monotonic(); plan = read(H/'monet-global-radius-intent-v1.json')
    write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    source_record = read(SOURCE/'summary.json')
    for name, digest in source_record['files'].items(): checked(SOURCE/name, digest)
    eligible = np.load(SOURCE/'eligible-reference.bool.npy')
    assert int(eligible.sum()) == source_record['reference_rows']
    specs = read(SOURCE/'query-roles.json'); queryids = np.load(SOURCE/'query-fullpos.u32.npy')
    offsets = np.load(SOURCE/'truth-indptr.u32.npy'); truth = np.load(SOURCE/'truth-indices.u32.npy')
    weights = np.load(SOURCE/'truth-weights.f64.npy')
    assert eligible[truth].all() and not eligible[queryids].any()
    results = {}
    for d in [2, 3]:
        check(); tick = time.monotonic(); destination = OUT/f'{d}d'; destination.mkdir()
        path = S/('monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905')/'coords.f32.npy'
        before = header(path)
        expected = next(item for item in read(H/'monet-regional-roles-v1/summary.json')['map_headers'] if item['path'] == str(path))
        assert before == expected
        map_digest = sha(path); mm = np.load(path, mmap_mode='r')
        coords = mm[eligible].astype(np.float64)
        queries = np.array([i for i, r in enumerate(specs) if r['dimension'] == d], np.int32)
        edges = np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in queries])
        edge_q = np.concatenate([np.full(offsets[i+1]-offsets[i], i, np.int32) for i in queries])
        edge_points = mm[truth[edges]].astype(np.float64)
        qpoints = mm[queryids].astype(np.float64)
        centers = np.load(H/f'monet-scale-geometry/clip4m-{d}d/centers.f64.npy')
        region_centers = centers[[specs[int(i)]['window'] for i in edge_q]]
        del mm; gc.collect()
        assert np.isfinite(coords).all() and coords.shape == (source_record['reference_rows'], d)
        write(OUT/'progress.json', {'status': 'building_eligible_full_map_tree', 'utc': now(), 'dimension': d, 'rows': len(coords)})
        tree_start = time.monotonic(); tree = cKDTree(coords, leafsize=64, compact_nodes=False, balanced_tree=False)
        tree_seconds = time.monotonic()-tree_start; modes = {}
        for mode, origins in [('regional_center', region_centers), ('native_query', qpoints[edge_q])]:
            check(); distance = np.linalg.norm(edge_points-origins, axis=1)
            tolerance = 8*np.finfo(np.float64).eps*np.maximum(1, distance)
            lower = np.empty(len(edges), np.uint32); upper = np.empty(len(edges), np.uint32)
            for begin in range(0, len(edges), 128):
                check(); end = min(begin+128, len(edges))
                low = distance[begin:end]-tolerance[begin:end]
                lower[begin:end] = np.where(low >= 0, tree.query_ball_point(origins[begin:end], np.maximum(0, low), workers=4, return_length=True), 0)
                upper[begin:end] = tree.query_ball_point(origins[begin:end], distance[begin:end]+tolerance[begin:end], workers=4, return_length=True)
                write(OUT/'progress.json', {'status': 'counting_complete_geometric_rank_bands', 'utc': now(), 'dimension': d,
                      'center_mode': mode, 'edges_completed': end, 'total_edges': len(edges), 'seconds_dimension': time.monotonic()-tick})
            assert np.all(lower < upper)
            # One deterministic truth edge per original region gets an all-row
            # Euclidean scan independent of the spatial tree implementation.
            witnesses = np.array([next(i for i, q in enumerate(edge_q) if specs[int(q)]['window'] == w) for w in range(16)])
            lo_count = np.zeros(16, np.int64); hi_count = np.zeros(16, np.int64)
            for begin in range(0, len(coords), 262144):
                check(); block = coords[begin:begin+262144]
                dd = np.linalg.norm(block[:, None, :]-origins[witnesses][None, :, :], axis=2)
                lo_count += (dd <= distance[witnesses]-tolerance[witnesses]).sum(0)
                hi_count += (dd <= distance[witnesses]+tolerance[witnesses]).sum(0)
            np.testing.assert_array_equal(lower[witnesses], lo_count)
            np.testing.assert_array_equal(upper[witnesses], hi_count)
            credit = np.clip((SIZES[None, :]-lower[:, None].astype(np.int64))/(upper-lower)[:, None], 0., 1.)
            coverage = np.stack([np.sum(weights[edges[edge_q == q], None]*credit[edge_q == q], axis=0)/15 for q in queries])
            assert np.all(np.diff(coverage, axis=1) >= -1e-14)
            for name, value in [('lower.u32', lower), ('upper.u32', upper), ('coverage.f64', coverage)]:
                np.save(destination/f'{mode}-{name}.npy', value)
            region_means = np.stack([coverage[[specs[int(q)]['window'] == w for q in queries]].mean(0) for w in range(16)])
            modes[mode] = {'mean_source15_coverage': coverage.mean(0).tolist(),
                          'regional_means': region_means.tolist(),
                          'inner_mean': coverage[[specs[int(q)]['development_local_row'] < 64 for q in queries]].mean(0).tolist(),
                          'outer_mean': coverage[[specs[int(q)]['development_local_row'] >= 64 for q in queries]].mean(0).tolist(),
                          'rank_band_counts_independent_full_scan_witnesses': witnesses.tolist(),
                          'all16_exhaustive_rank_witnesses_exact': True,
                          'largest_geometric_tie_group': int((upper-lower).max())}
        np.save(destination/'source-truth-edge-indices.u32.npy', edges.astype(np.uint32))
        np.save(destination/'query-indices.u32.npy', queries.astype(np.uint32))
        assert header(path) == before
        record = {'status': 'complete', 'utc': now(), 'dimension': d, 'seconds': time.monotonic()-tick,
                  'tree_build_seconds': tree_seconds, 'sizes': SIZES.tolist(), 'modes': modes,
                  'source_truth_receipt_sha256': sha(SOURCE/'summary.json'), 'fullmap_header': before,
                  'fullmap_sha256': map_digest,
                  'files': {p.name: sha(p) for p in destination.glob('*.npy')}, 'confirmation_quality_opened': False}
        write(destination/'complete.json', record); results[str(d)] = record
        del tree, coords; gc.collect()
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'dimensions': results, 'sizes': SIZES.tolist(), 'queries': 512,
          'scope': 'Exact global source-neighbor coverage versus eligible geometric-context population. Fixed preexisting development queries; not recall of a fitted layout or a corpus probability sample. Geometric ranks include every globally eligible row; per-query exact-vector clones are excluded from source truth only.',
          'fractional_geometric_boundary_ties': True, 'no_features_fitted_or_new_embedding_cache': True,
          'confirmation_quality_opened': False})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
