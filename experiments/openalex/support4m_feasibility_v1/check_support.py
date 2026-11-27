"""No corpus fitting: fixed identity checks, byte arithmetic and synthetic sparse probes."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import resource
import shutil
import time
import traceback
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
import openTSNE
from openTSNE import TSNEEmbedding, affinity, _tsne

ROOT = Path('/data/openalex-denseon/20261012T073823Z')
C = ROOT / 'research/fidelity-20261017'
STUDY = C / 'support-4m-feasibility-v1'
CODE = C / 'support-4m-feasibility-code-v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, record):
    Path(path).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')


def guard(started):
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    assert available > 16 * 2**30 and shutil.disk_usage(C).free > 150.05 * 2**30
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 < 8 * 2**30
    assert time.monotonic() - started < 1200 and time.time() < 1792283127


def run():
    started = time.monotonic()
    assert not (STUDY / 'complete.json').exists()
    plan, execution = read(STUDY / 'contract.json'), read(STUDY / 'execution.json')
    assert sha(STUDY / 'contract.json') == execution['contract_sha256']
    assert sha(CODE / 'manifest.json') == execution['manifest_sha256']
    for name, digest in read(CODE / 'manifest.json').items():
        assert sha(CODE / name) == digest
    for path, digest in plan['input_sha256'].items():
        guard(started)
        assert sha(path) == digest
    two = np.load(ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy')
    four = np.load(ROOT / 'training/uniform-4000000/graph/store_rows.u32.npy')
    pool = np.load(ROOT / 'qualified-selection/pool_store_rows.u32.npy', mmap_mode='r')
    assert two.shape == (2000000,) and four.shape == (4000000,)
    np.testing.assert_array_equal(four, pool[:4000000])
    np.testing.assert_array_equal(four[:2000000], two)
    assert np.all(four >= 260000) and len(np.unique(four)) == len(four)
    for count in [2000000, 4000000]:
        folder = ROOT / f'training/uniform-{count}/graph'
        receipt = read(folder / 'complete.json')
        assert receipt['status'] == 'passed'
        expected = receipt.get('store_rows_sha256') or receipt['files']['store_rows.u32.npy']['sha256']
        assert sha(folder / 'store_rows.u32.npy') == expected
    for role in ['reference', 'query']:
        assert np.intersect1d(four, np.load(C / f'density-2m-v1/{role}_store_rows.u32.npy')).size == 0
    assert read(ROOT / 'qualified-selection/complete.json')['evaluation_pool_overlap_families'] == 0
    identities = {'status': 'passed', 'nested_prefix_exact': True, 'both_evaluation_panels_and_final_roles_disjoint': True,
                  'vector_family_exclusions': 'inherited qualified-selection receipt; vector store not reread in this diagnostic'}
    del two, four, pool
    cfg = plan['affinity_fixture']
    rng = np.random.default_rng(cfg['seed'])
    n, k = cfg['rows'], cfg['neighbors']
    neighbors = ((np.arange(n)[:, None] + np.arange(1, k + 1)[None, :]) % n).astype(np.int32)
    distances = np.sort(rng.uniform(.03, 1.2, size=(n, k)), axis=1).astype(np.float32).astype(np.float64)
    standard = affinity.joint_probabilities_nn(neighbors, distances, [100], n_jobs=4)
    conditional = np.empty((n, k), dtype=np.float64)
    for begin in range(0, n, cfg['chunk_rows']):
        end = min(begin + cfg['chunk_rows'], n)
        conditional[begin:end] = _tsne.compute_gaussian_perplexity(distances[begin:end], np.array([100.]), num_threads=4)
    all_rows = np.asarray(_tsne.compute_gaussian_perplexity(distances, np.array([100.]), num_threads=4))
    np.testing.assert_array_equal(conditional, all_rows)
    streamed = csr_matrix((conditional.ravel(), neighbors.ravel(), np.arange(0, n * k + 1, k, dtype=np.int32)), shape=(n, n))
    streamed = streamed + streamed.T
    streamed.data /= 2
    streamed.data /= np.sum(streamed)
    standard.sort_indices()
    streamed.sort_indices()
    np.testing.assert_array_equal(streamed.indices, standard.indices)
    np.testing.assert_array_equal(streamed.indptr, standard.indptr)
    np.testing.assert_array_equal(streamed.data, standard.data)
    probes = {}
    for dimension in [2, 3]:
        initial = rng.normal(0, .01, size=(n, dimension))
        expected = None
        for width in [32, 64]:
            guard(started)
            matrix = streamed.copy()
            matrix.indices = matrix.indices.astype(f'int{width}')
            matrix.indptr = matrix.indptr.astype(f'int{width}')
            bound = affinity.PrecomputedAffinities(matrix, normalize=False)
            assert bound.P.indices.dtype == np.dtype(f'int{width}')
            embedding = TSNEEmbedding(initial.copy(), bound, random_state=0, n_jobs=4,
                negative_gradient_method='fft' if dimension == 2 else 'bh',
                learning_rate='auto', momentum=.8, dof=1, max_step_norm=5)
            status = {'index_dtype': str(matrix.indices.dtype), 'indptr_dtype': str(matrix.indptr.dtype)}
            try:
                embedding.optimize(5, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
                result = np.array(embedding)
                assert np.isfinite(result).all()
                if width == 32:
                    expected = result
                else:
                    np.testing.assert_array_equal(result, expected)
                status.update({'supported': True, 'coordinates_match_int32': True})
            except (ValueError, TypeError) as exc:
                if width == 32:
                    raise
                status.update({'supported': False, 'error': str(exc), 'coordinates_match_int32': False})
            probes[f'{dimension}d-int{width}'] = status
    # Persistent arrays, not an estimate of transient resident memory.
    rows, edges = 4000000, 4000000 * 300
    upper_entries = 2 * edges
    components = {'FP32_768D_anchor_vectors': rows * 768 * 4,
        'uint32_neighbors_and_FP32_distances': edges * 8,
        'FP64_conditional_probability_workspace_retained': edges * 8,
        'joint_CSR_FP64_values_int64_indices_and_indptr': upper_entries * 16 + (rows + 1) * 8,
        'evaluation30_neighbors_and_cosines': 2005000 * 30 * 8,
        'native_initial_final_coordinate_arrays_both_dimensions': rows * 5 * (4 + 8 + 8),
        'compact_optimizer_checkpoints_both_dimensions_three_copies': rows * 5 * 8 * 3 * 3,
        'four_evaluation_maps': 2005000 * 5 * 4 * 2,
        'bootstrap_scores_figures_code_and_headroom': 5 * 2**30}
    # Independent integer arithmetic of the symmetric bound, including index width.
    assert upper_entries == 2400000000 and upper_entries > np.iinfo(np.int32).max
    assert components['joint_CSR_FP64_values_int64_indices_and_indptr'] == 38432000008
    calculated_gib = sum(components.values()) / 2**30
    proposed_reservation = math.ceil(calculated_gib / 5) * 5
    prior = read(C / 'large-tsne-2m-v1/preparation-complete.json')
    fit2 = read(C / 'native-refinement-transport-v1/fit/i00050/complete.json')['fit_seconds']
    fit3 = read(C / 'native-refinement-3d-v2/fit/i00200/complete.json')['fit_seconds']
    fit2_forecast = fit2 * 2 * math.log(4000000) / math.log(2000000)
    fit3_forecast = fit3 * 2 * math.log(4000000) / math.log(2000000)
    forecast = {'2D50_seconds': fit2_forecast, '3D200_seconds': fit3_forecast,
        'both_fit_seconds_with50pct_margin': (fit2_forecast + fit3_forecast) * 1.5,
        'graph_and_search_seconds_at4times_prior': prior['seconds_total'] * 4,
        'GPU_reading_twice_prior_bytes': prior['peak_device_bytes'] * 2,
        'whole_device_cap_bytes': 30000000000,
        'limitation': 'Rough scaling only; index build peaks, affinity construction, full-size optimization and restart still need qualification. Prior device reading is not a proof of instantaneous peak.'}
    guard(started)
    record = {'status': 'complete', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'contract_sha256': sha(STUDY / 'contract.json'), 'identity_checks': identities,
        'conditional_chunking_bit_identical': True, 'symmetric_joint_matrix_bit_identical': True,
        'sparse_index_optimizer_probes': probes,
        'upper_bound_entries_exceed_signed_int32': True, 'storage_components_bytes': components,
        'persistent_and_reserved_upper_gib': calculated_gib, 'suggested_future_reservation_gib': proposed_reservation,
        'disk_free_gib': shutil.disk_usage(C).free / 2**30, 'forecast_not_measurement': forecast,
        'installed': {'openTSNE': openTSNE.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__},
        'remaining_requirements': ['full4M GPU graph/search quality and memory qualification',
            'actual symmetric nonzero count and compatible index representation',
            'bounded-memory full affinity construction plus fingerprints and probability witnesses',
            '4M projection semantics with2M native300K weights and unchanged starting scale',
            'full-size optimizer restart/timing and a fixed quality contract beforefit'],
        'no_GPU_used': True, 'no_new_fit_admitted': True, 'no_graph_build_admitted': True,
        'final_test_queries_used': False, 'seconds': time.monotonic() - started,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    write(STUDY / 'complete.json', record)
    print(json.dumps(record))


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except Exception:
        if STUDY.exists() and not (STUDY / 'failure.json').exists():
            write(STUDY / 'failure.json', {'status': 'failed', 'utc': datetime.now(timezone.utc).isoformat(),
                                          'traceback': traceback.format_exc()})
        raise
