"""Training-only geometry diagnostic before any normal-phase refinement fit."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
OUT = C/'native-refinement-scale-v1'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*2**20), b''):
            result.update(block)
    return result.hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    started = time.monotonic(); deadline = min(time.time()+120, 1792283127)
    execution = read(OUT/'execution.json')
    assert sha(Path(__file__)) == execution['worker_sha256']
    if (OUT/'complete.json').exists():
        raise FileExistsError('Preserve completed diagnostic')
    def check():
        available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                             if x.startswith('MemAvailable:')))*1024
        if time.time() >= deadline:
            raise TimeoutError('Diagnostic deadline')
        if shutil.disk_usage(C).free < 150*2**30 or available < 16*2**30:
            raise MemoryError('Diagnostic disk/host floor')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 4*2**30:
            raise MemoryError('Diagnostic RSS cap')
    for path, digest in execution['input_sha256'].items():
        check()
        assert sha(Path(path)) == digest, path
    identities = np.load(execution['training_store_rows'])
    assert identities.shape == (2000000,) and identities.min() >= 260000 and identities.max() < 24260000
    rows = np.sort(np.random.default_rng(execution['seed']).choice(2000000, 2048, replace=False))
    np.save(OUT/'sampled_training_indices.u32.npy', rows.astype(np.uint32))
    graph = np.load(C/'large-tsne-2m-v1/graph/neighbors.u32.npy', mmap_mode='r')
    cdf = np.load(C/'affinity-sampler-prep-v2/conditional-cdf.f64.npy', mmap_mode='r')
    neighbors = np.asarray(graph[rows]); weights = np.diff(cdf[rows], prepend=0, axis=1)
    assert neighbors.shape == weights.shape == (2048, 300)
    assert neighbors.min() >= 0 and neighbors.max() < 2000000
    assert (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-14, rtol=0)
    records = {}
    for name, filename in execution['coordinates'].items():
        check(); coords = np.asarray(np.load(filename), dtype=np.float64)
        assert coords.shape == (2000000, 2) and np.isfinite(coords).all()
        center = coords.mean(axis=0); centered = coords-center
        covariance = centered.T @ centered/len(coords)
        radius = np.linalg.norm(centered, axis=1)
        tree = cKDTree(coords)
        nearest = np.empty(len(coords), dtype=np.float64)
        for begin in range(0, len(coords), 65536):
            check()
            nearest[begin:begin+65536] = tree.query(coords[begin:begin+65536], k=2, workers=4)[0][:, 1]
        witnesses = []
        for idx in rows[[0, 1, 271, 511, 1023, 1535, 2046, 2047]]:
            distance2 = np.einsum('ij,ij->i', coords-coords[idx], coords-coords[idx])
            distance2[idx] = np.inf
            expected = float(np.sqrt(distance2.min()))
            np.testing.assert_allclose(nearest[idx], expected, atol=1e-12, rtol=1e-12)
            witnesses.append({'training_row': int(idx), 'nearest_distance': expected})
        separation = np.linalg.norm(coords[rows, None]-coords[neighbors], axis=2)
        weighted_square = (weights*separation**2).sum(axis=1)
        weighted_attraction = (weights*np.log1p(separation**2)).sum(axis=1)
        records[name] = {'coordinate_sha256': sha(Path(filename)), 'center': center.tolist(),
            'std': np.std(coords, axis=0).tolist(), 'covariance': covariance.tolist(),
            'radial_RMS': float(np.sqrt(np.trace(covariance))),
            'radius_quantiles_10_50_90_99': np.quantile(radius, [.1, .5, .9, .99]).tolist(),
            'nearest_distance_quantiles_10_50_90_99': np.quantile(nearest, [.1, .5, .9, .99]).tolist(),
            'zero_nearest_distance_rows': int(np.sum(nearest == 0)),
            'source300_neighbor_distance_quantiles_10_50_90_99': np.quantile(separation, [.1, .5, .9, .99]).tolist(),
            'mean_p100_weighted_squared_neighbor_distance': float(weighted_square.mean()),
            'mean_p100_weighted_log1p_squared_neighbor_distance': float(weighted_attraction.mean()),
            'scope_of_weighted_statistics': '2048 uniform training anchors and their same300 source neighbors; attraction component only, not KL or quality.',
            'exact_nearest_distance_witnesses': witnesses}
        del coords, centered, tree, nearest, radius, separation
    raw, trained, tiny = [records[k] for k in ['native300k', 'pca_tsne2250', 'prior_tiny_native_initialization']]
    factor = trained['radial_RMS']/raw['radial_RMS']
    result = {'status': 'complete_training_geometry_only', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'worker_sha256': sha(Path(__file__)), 'execution_sha256': sha(OUT/'execution.json'), 'records': records,
        'native_to_trained_tsne_isotropic_RMS_factor': factor,
        'native_to_trained_tsne_median_NN_factor': trained['nearest_distance_quantiles_10_50_90_99'][1]/raw['nearest_distance_quantiles_10_50_90_99'][1],
        'prior_tiny_to_raw_native_RMS_ratio': tiny['radial_RMS']/raw['radial_RMS'],
        'RMS_matched_native_median_NN_distance': factor*raw['nearest_distance_quantiles_10_50_90_99'][1],
        'sampled_training_indices_sha256': sha(OUT/'sampled_training_indices.u32.npy'),
        'interpretation': 'Global RMS matching is a training-only scalar calibration, not a measured refinement gain or optimum. Fresh normal-phase optimization has not run.',
        'new_fit_registered': False, 'new_quality_scores_computed': False,
        'evaluation_coordinates_read': False, 'GPU_used': False, 'final_test_queries_used': False,
        'seconds': time.monotonic()-started, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
    check(); write(OUT/'complete.json', result)
    print(json.dumps({'seconds': result['seconds'], 'RMS_factor': factor,
                      'median_NN_factor': result['native_to_trained_tsne_median_NN_factor'],
                      'raw_native_std': raw['std'], 'tsne_std': trained['std']}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
