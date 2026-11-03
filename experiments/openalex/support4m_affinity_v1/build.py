"""Build the same p100 joint distribution using read-only inputs and row blocks."""
import gc
import math
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import resource
import time
import traceback
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
import openTSNE
from openTSNE import affinity, _tsne
from common import C, CODE, GRAPH, STUDY, now, read, write, sha, guard, drop, progress


def csr(data, indices, indptr, shape):
    # Assign explicitly: scipy's constructor may downcast a valid int64 index.
    result = csr_matrix(shape, dtype=np.float64)
    result.data, result.indices, result.indptr = data, indices, indptr
    return result


def block_joint(conditional, neighbors, directory, block_rows, report):
    """Two passes over small sums; one directed transpose in RAM, joint arrays on disk."""
    n, k = neighbors.shape
    directed = csr(conditional.reshape(-1), neighbors.reshape(-1).view(np.int32),
                   np.arange(0, n * k + 1, k, dtype=np.int32), (n, n))
    assert n * k < np.iinfo(np.int32).max
    report('transpose')
    transpose = directed.T.tocsr()
    drop(conditional)
    drop(neighbors)
    indptr = np.lib.format.open_memmap(directory / 'indptr.i64.npy', mode='w+', dtype=np.int64, shape=(n + 1,))
    indptr[0] = 0
    total = 0
    for begin in range(0, n, block_rows):
        end = min(begin + block_rows, n)
        block = directed[begin:end] + transpose[begin:end]
        indptr[begin + 1:end + 1] = block.indptr[1:].astype(np.int64) + total
        total += block.nnz
        del block
        if begin % (block_rows * 16) == 0:
            drop(conditional)
            drop(neighbors)
            report('count_joint', rows=end, nnz=total)
    indptr.flush()
    data = np.lib.format.open_memmap(directory / 'data.f64.npy', mode='w+', dtype=np.float64, shape=(total,))
    indices = np.lib.format.open_memmap(directory / 'indices.i64.npy', mode='w+', dtype=np.int64, shape=(total,))
    for begin in range(0, n, block_rows):
        end = min(begin + block_rows, n)
        block = directed[begin:end] + transpose[begin:end]
        low, high = int(indptr[begin]), int(indptr[end])
        np.testing.assert_array_equal(block.indptr, indptr[begin:end + 1] - low)
        data[low:high] = block.data / 2
        indices[low:high] = block.indices
        del block
        if begin % (block_rows * 16) == 0:
            drop(data, True)
            drop(indices, True)
            drop(conditional)
            drop(neighbors)
            report('write_joint', rows=end, nnz=total)
    del transpose, directed
    gc.collect()
    drop(conditional)
    drop(neighbors)
    drop(data, True)
    drop(indices, True)
    joint = csr(data, indices, indptr, (n, n))
    report('normalize_joint', nnz=total)
    normalizer = float(np.sum(joint))
    assert math.isfinite(normalizer) and normalizer > 0
    # Preserve installed openTSNE's sparse in-place division semantics.
    joint /= normalizer
    assert np.shares_memory(joint.data, data)
    drop(data, True)
    drop(indices, True)
    drop(indptr, True)
    return joint, normalizer


def fixture():
    directory = STUDY / 'fixture'
    directory.mkdir()
    n, k = 4096, 300
    rng = np.random.default_rng(2026101808)
    # Circular distinct non-self neighbors, with randomized per-row index order.
    nn = ((np.arange(n)[:, None] + np.arange(1, k + 1)[None, :]) % n).astype(np.uint32)
    for row in nn:
        rng.shuffle(row)
    distances = np.sort(rng.uniform(.03, 1.2, size=(n, k)), axis=1)
    original = affinity.joint_probabilities_nn(nn, distances, [100.], n_jobs=16)
    np.save(directory / 'neighbors.u32.npy', nn)
    cp = np.lib.format.open_memmap(directory / 'conditional.f64.npy', mode='w+', dtype=np.float64, shape=(n, k))
    for begin in range(0, n, 64):
        cp[begin:begin + 64] = _tsne.compute_gaussian_perplexity(distances[begin:begin + 64], np.array([100.]), num_threads=16)
    np.testing.assert_array_equal(cp, np.asarray(_tsne.compute_gaussian_perplexity(distances, np.array([100.]), num_threads=16)))
    cp.flush()
    del cp
    sources = [directory / name for name in ['neighbors.u32.npy', 'conditional.f64.npy']]
    before = {str(p): sha(p) for p in sources}
    neighbors = np.load(sources[0], mmap_mode='r')
    conditional = np.load(sources[1], mmap_mode='r')
    actual, normalizer = block_joint(conditional, neighbors, directory, 64, lambda *args, **kwargs: guard())
    np.testing.assert_array_equal(actual.indptr, original.indptr)
    np.testing.assert_array_equal(actual.indices, original.indices)
    np.testing.assert_array_equal(actual.data, original.data)
    assert actual.indices.dtype == actual.indptr.dtype == np.dtype('int64')
    assert before == {str(p): sha(p) for p in sources}
    record = {'status': 'passed', 'rows': n, 'k': k, 'chunk_rows': 64,
              'readonly_inputs_unchanged': True, 'conditional_chunking_bit_exact': True,
              'joint_values_and_index_order_bit_exact': True, 'joint_indices_int64': True,
              'normalizer': normalizer, 'installed_openTSNE': openTSNE.__version__,
              'installed_scipy': scipy.__version__, 'installed_numpy': np.__version__}
    write(STUDY / 'fixture-passed.json', record)
    return record


def run():
    started = time.monotonic()
    assert not (STUDY / 'complete.json').exists()
    plan, execution = read(STUDY / 'contract.json'), read(STUDY / 'execution.json')
    assert sha(STUDY / 'contract.json') == execution['contract_sha256']
    assert sha(CODE / 'manifest.json') == execution['manifest_sha256']
    for name, digest in read(CODE / 'manifest.json').items():
        assert sha(CODE / name) == digest
    for path, digest in plan['input_sha256'].items():
        guard()
        assert sha(path) == digest
    fixture_result = fixture()
    progress('conditional_probabilities')
    n, k = 4000000, 300
    neighbors = np.load(GRAPH / 'graph/neighbors.u32.npy', mmap_mode='r')
    distances = np.load(GRAPH / 'graph/cosine-distance.f32.npy', mmap_mode='r')
    assert neighbors.shape == distances.shape == (n, k)
    probability_path = STUDY / 'conditional.f64.npy'
    cp = np.lib.format.open_memmap(probability_path, mode='w+', dtype=np.float64, shape=(n, k))
    row_mass = np.empty(n)
    perplexity = np.empty(n)
    for begin in range(0, n, 4096):
        end = min(begin + 4096, n)
        values = np.asarray(_tsne.compute_gaussian_perplexity(np.array(distances[begin:end], dtype=np.float64),
                            np.array([100.]), num_threads=16))
        assert np.isfinite(values).all() and np.all(values >= 0)
        cp[begin:end] = values
        mass = values.sum(axis=1)
        assert np.all(mass > 0)
        row_mass[begin:end] = mass
        normalized = values / mass[:, None]
        entropy = -np.sum(np.where(normalized > 0, normalized * np.log(np.maximum(normalized, np.finfo(float).tiny)), 0), axis=1)
        perplexity[begin:end] = np.exp(entropy)
        if begin % (4096 * 16) == 0:
            drop(cp, True)
            drop(distances)
            progress('conditional_probabilities', rows=end, seconds=time.monotonic() - started)
    cp.flush()
    del cp, values, normalized, distances
    np.save(STUDY / 'conditional-row-mass.f64.npy', row_mass)
    np.save(STUDY / 'conditional-perplexity.f64.npy', perplexity)
    cp = np.load(probability_path, mmap_mode='r')
    joint, normalizer = block_joint(cp, neighbors, STUDY, 8192, progress)
    mass = float(np.sum(joint))
    assert abs(mass - 1) < 1e-12 and joint.shape == (n, n)
    assert joint.indices.dtype == joint.indptr.dtype == np.dtype('int64')
    # Full finite/range checks in bounded chunks; no materialized dense matrix.
    for begin in range(0, joint.nnz, 1048576):
        values = joint.data[begin:begin + 1048576]
        ids = joint.indices[begin:begin + 1048576]
        assert np.isfinite(values).all() and np.all(values >= 0)
        assert np.all((ids >= 0) & (ids < n))
        if begin % (1048576 * 32) == 0:
            guard()
    assert np.all(np.diff(joint.indptr) >= 0) and joint.indptr[-1] == joint.nnz
    # Fixed pair witnesses compare against conditional directions, without sparse addition.
    witnesses, maximum_error = [], 0.
    for row in [0, 1, 271, 999999, 1999999, 2000000, 2999999, 3999999]:
        for column in [row, int(neighbors[row, 0]), int(neighbors[row, 149]), int(neighbors[row, 299]), (row + 196613) % n]:
            a = float(cp[row][neighbors[row] == column].sum())
            b = float(cp[column][neighbors[column] == row].sum())
            expected = (a + b) / 2 / normalizer
            actual, reverse = float(joint[row, column]), float(joint[column, row])
            error = max(abs(actual - expected), abs(actual - reverse))
            assert error <= max(1e-20, abs(expected) * 1e-12)
            maximum_error = max(maximum_error, error)
            witnesses.append([row, column, actual, expected, reverse])
    # Check the solver independently of the chunk boundaries at fixed corpus rows.
    distances = np.load(GRAPH / 'graph/cosine-distance.f32.npy', mmap_mode='r')
    rows = [0, 1, 271, 999999, 1999999, 2000000, 2999999, 3999999]
    replay = np.asarray(_tsne.compute_gaussian_perplexity(np.array(distances[rows], dtype=np.float64), np.array([100.]), num_threads=4))
    np.testing.assert_array_equal(replay, cp[rows])
    guard()
    files = {p.name: sha(p) for p in sorted(STUDY.glob('*.npy'))}
    for name in ['neighbors.u32.npy', 'cosine-distance.f32.npy']:
        assert sha(GRAPH / 'graph' / name) == plan['input_sha256'][str(GRAPH / 'graph' / name)]
    record = {'status': 'complete', 'completed_utc': now(), 'contract_sha256': sha(STUDY / 'contract.json'),
        'fixture': fixture_result, 'anchors': n, 'neighbors': k, 'perplexity_target': 100,
        'nnz': int(joint.nnz), 'data_dtype': str(joint.data.dtype), 'indices_dtype': str(joint.indices.dtype),
        'indptr_dtype': str(joint.indptr.dtype), 'normalizer_before_pair_normalization': normalizer,
        'normalized_mass': mass, 'conditional_row_mass_range': [float(row_mass.min()), float(row_mass.max())],
        'conditional_perplexity_quantiles': np.quantile(perplexity, [0, .001, .01, .5, .99, .999, 1]).tolist(),
        'conditional_perplexity_outside95_105_rows': int(np.count_nonzero((perplexity < 95) | (perplexity > 105))),
        'solver_policy': 'Installed openTSNE solver unchanged; probability/perplexity exceptions recorded, no retuning.',
        'pair_witnesses': witnesses, 'maximum_pair_error': maximum_error,
        'selected_solver_replay_exact': True, 'input_graph_unchanged': True,
        'files': files, 'stored_bytes': sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file()),
        'seconds': time.monotonic() - started, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'GPU_used': False, 'coordinate_fit_admitted': False, 'final_test_queries_used': False}
    write(STUDY / 'complete.json', record)
    print({'status': 'complete', 'nnz': joint.nnz, 'seconds': record['seconds'], 'peak_RSS_bytes': record['peak_RSS_bytes']}, flush=True)


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4, user_api='blas'):
            run()
    except BaseException:
        write(STUDY / 'failure.json', {'status': 'failed', 'utc': now(), 'traceback': traceback.format_exc()})
        raise
