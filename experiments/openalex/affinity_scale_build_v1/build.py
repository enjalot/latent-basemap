"""Two fixed attraction targets on the original2M k300 support."""
import gc
import pickle
import resource
import time
import traceback
import numpy as np
from scipy.sparse import csr_matrix
from openTSNE import _tsne, affinity, nearest_neighbors
from threadpoolctl import threadpool_limits
from build_common import *


def csr(data, indices, indptr, shape):
    result = csr_matrix(shape, dtype=np.float64)
    result.data, result.indices, result.indptr = data, indices, indptr
    return result


def array_sha(array):
    digest = hashlib.sha256()
    buf = memoryview(array).cast('B')
    for begin in range(0, len(buf), 8 * 2**20):
        digest.update(buf[begin:begin + 8 * 2**20])
    return digest.hexdigest()


def save_blocks(n, directory, make_block, divisor, evict, report, block_rows=8192):
    """Count and write exact-size int32 CSR; no full sparse addition allocation."""
    directory.mkdir(exist_ok=False)
    ptr = np.lib.format.open_memmap(directory / 'indptr.i32.npy', mode='w+', dtype=np.int32, shape=(n + 1,))
    ptr[0] = 0
    total = 0
    for begin in range(0, n, block_rows):
        end = min(begin + block_rows, n)
        block = make_block(begin, end)
        current = block.indptr[1:].astype(np.int64) + total
        total += block.nnz
        assert total < np.iinfo(np.int32).max
        ptr[begin + 1:end + 1] = current
        del block, current
        if begin % (block_rows * 16) == 0:
            evict()
            report('count_' + directory.name, rows=end, nnz=total)
    assert total <= 2 * n * 300
    values = np.lib.format.open_memmap(directory / 'data.f64.npy', mode='w+', dtype=np.float64, shape=(total,))
    ids = np.lib.format.open_memmap(directory / 'indices.i32.npy', mode='w+', dtype=np.int32, shape=(total,))
    for begin in range(0, n, block_rows):
        end = min(begin + block_rows, n)
        block = make_block(begin, end)
        low, high = int(ptr[begin]), int(ptr[end])
        np.testing.assert_array_equal(block.indptr, ptr[begin:end + 1].astype(np.int64) - low)
        values[low:high] = block.data / divisor
        ids[low:high] = block.indices
        del block
        if begin % (block_rows * 16) == 0:
            drop(values, True)
            drop(ids, True)
            evict()
            report('write_' + directory.name, rows=end, nnz=total)
    result = csr(values, ids, ptr, (n, n))
    report('normalize_' + directory.name, nnz=total)
    norm = float(np.sum(result))
    assert np.isfinite(norm) and norm > 0
    result /= norm
    assert np.shares_memory(result.data, values)
    assert abs(float(np.sum(result)) - 1) < 1e-12
    for a in [values, ids, ptr]:
        drop(a, True)
    return result, norm


def fixture():
    directory = STUDY / 'fixture'
    directory.mkdir()
    n, k = 1024, 300
    rng = np.random.default_rng(2026101811)
    neighbors = ((np.arange(n)[:, None] + np.arange(1, k + 1)[None]) % n).astype(np.int32)
    for row in neighbors:
        rng.shuffle(row)
    distances = np.sort(rng.uniform(.03, .8, size=(n, k)), axis=1)
    cp = np.asarray(_tsne.compute_gaussian_perplexity(distances, np.array([30.]), num_threads=4))
    directed = csr(cp.reshape(-1), neighbors.reshape(-1), np.arange(0, n * k + 1, k, dtype=np.int32), (n, n))
    transpose = directed.T.tocsr()
    for a in [directed.data, directed.indices, directed.indptr, transpose.data, transpose.indices, transpose.indptr]:
        a.flags.writeable = False
    produced, _ = save_blocks(n, directory / 'p30', lambda a, b: directed[a:b] + transpose[a:b],
        2, lambda: None, lambda *a, **kw: guard(), 64)
    expected = affinity.joint_probabilities_nn(neighbors, distances, [30], n_jobs=4)
    p100 = affinity.joint_probabilities_nn(neighbors, distances, [100], n_jobs=4)
    for key in ['data', 'indices', 'indptr']:
        np.testing.assert_array_equal(getattr(produced, key), getattr(expected, key))
    mean, _ = save_blocks(n, directory / 'mean30_100', lambda a, b: produced[a:b] + p100[a:b],
        1, lambda: None, lambda *a, **kw: guard(), 64)
    official = affinity.Multiscale(perplexities=[30, 100], n_jobs=4, random_state=0,
        knn_index=nearest_neighbors.PrecomputedNeighbors(neighbors, distances)).P
    # Sparse addition's index order is stable for the same operand order.
    for key in ['data', 'indices', 'indptr']:
        np.testing.assert_array_equal(getattr(mean, key), getattr(official, key))
    return {'status': 'passed', 'rows': n, 'common_k': k, 'chunk_rows': 64,
        'p30_joint_values_and_order_exact': True, 'mean_matches_official_Multiscale_exactly': True,
        'readonly_directed_inputs': True, 'output_indices_int32': True}


def validate_matrix(P):
    assert P.shape == (2000000, 2000000)
    assert P.indices.dtype == P.indptr.dtype == np.dtype('int32')
    assert np.all(np.diff(P.indptr) >= 0) and P.indptr[-1] == len(P.data)
    for begin in range(0, P.nnz, 1048576):
        values, ids = P.data[begin:begin + 1048576], P.indices[begin:begin + 1048576]
        assert np.isfinite(values).all() and np.all(values >= 0)
        assert np.all((ids >= 0) & (ids < 2000000))
        if begin % (1048576 * 32) == 0:
            guard()
    assert abs(float(np.sum(P)) - 1) < 1e-12


def run():
    started = time.monotonic()
    plan, execution = read(STUDY / 'contract.json'), read(STUDY / 'execution.json')
    assert sha(STUDY / 'contract.json') == execution['contract_sha256']
    assert sha(CODE / 'manifest.json') == execution['manifest_sha256']
    for name, digest in read(CODE / 'manifest.json').items():
        assert sha(CODE / name) == digest
    for path, digest in plan['input_sha256'].items():
        guard()
        assert sha(path) == digest
    write(STUDY / 'fixture-passed.json', fixture())
    n, k = 2000000, 300
    nn = np.load(GRAPH / 'neighbors.u32.npy', mmap_mode='r')
    distances = np.load(GRAPH / 'cosine-distance.f32.npy', mmap_mode='r')
    assert nn.shape == distances.shape == (n, k)
    cp = np.lib.format.open_memmap(STUDY / 'p30-conditional.f64.npy', mode='w+', dtype=np.float64, shape=(n, k))
    row_mass, realized = np.empty(n), np.empty(n)
    for begin in range(0, n, 4096):
        end = min(begin + 4096, n)
        values = np.asarray(_tsne.compute_gaussian_perplexity(np.array(distances[begin:end], dtype=np.float64), np.array([30.]), num_threads=4))
        assert np.isfinite(values).all() and np.all(values >= 0)
        mass = values.sum(axis=1)
        assert np.all(mass > 0)
        cp[begin:end] = values
        row_mass[begin:end] = mass
        values /= mass[:, None]
        realized[begin:end] = np.exp(-np.sum(values * np.log(np.maximum(values, np.finfo(float).tiny)), axis=1))
        if begin % (4096 * 16) == 0:
            drop(cp, True)
            drop(distances)
            progress('p30_conditional', rows=end)
    cp.flush()
    del cp, values, distances
    np.save(STUDY / 'p30-row-mass.f64.npy', row_mass)
    np.save(STUDY / 'p30-realized-perplexity.f64.npy', realized)
    cp = np.load(STUDY / 'p30-conditional.f64.npy', mmap_mode='r')
    directed = csr(cp.reshape(-1), nn.reshape(-1).view(np.int32), np.arange(0, n * k + 1, k, dtype=np.int32), (n, n))
    progress('p30_transpose')
    transpose = directed.T.tocsr()
    p30, p30norm = save_blocks(n, STUDY / 'p30', lambda a, b: directed[a:b] + transpose[a:b],
        2, lambda: (drop(cp), drop(nn)), progress)
    del transpose, directed
    gc.collect()
    validate_matrix(p30)
    drop(cp)
    drop(nn)
    progress('load_immutable_p100_parent')
    with (PARENT / 'state.pkl').open('rb') as stream:
        old = pickle.load(stream)
    assert old['completed_iterations'] == 2250 and old['binding'] == read(PARENT / 'contract.json')
    p100 = old['embedding'].affinities.P
    del old
    gc.collect()
    assert p100.shape == (n, n) and p100.nnz == 924809226
    fingerprints = {key: array_sha(getattr(p100, key)) for key in ['data', 'indices', 'indptr']}
    assert fingerprints == plan['p100_fingerprints']
    for key in ['data', 'indices', 'indptr']:
        getattr(p100, key).flags.writeable = False
    def evict_p30():
        for a in [p30.data, p30.indices, p30.indptr]:
            drop(a)
    mean, mean_norm = save_blocks(n, STUDY / 'mean30_100', lambda a, b: p30[a:b] + p100[a:b],
        1, evict_p30, progress)
    validate_matrix(mean)
    # Conditional and joint scalar pair witnesses use separate arithmetic.
    witnesses, max_error = [], 0.
    rows = [0, 1, 271, 999999, 1000000, 1999999]
    for row in rows:
        for column in [row, int(nn[row, 0]), int(nn[row, 149]), int(nn[row, 299]), (row + 104729) % n]:
            a = float(cp[row][nn[row] == column].sum())
            b = float(cp[column][nn[column] == row].sum())
            expected30 = (a + b) / 2 / p30norm
            actual30 = float(p30[row, column])
            expected_mean = (actual30 + float(p100[row, column])) / mean_norm
            actual_mean = float(mean[row, column])
            error = max(abs(actual30 - expected30), abs(actual30 - float(p30[column, row])),
                        abs(actual_mean - expected_mean), abs(actual_mean - float(mean[column, row])))
            assert error < 1e-20
            max_error = max(max_error, error)
            witnesses.append([row, column, actual30, expected30, actual_mean, expected_mean])
    assert {key: array_sha(getattr(p100, key)) for key in fingerprints} == fingerprints
    guard()
    files = {str(p.relative_to(STUDY)): sha(p) for p in sorted(STUDY.rglob('*.npy'))}
    assert sha(PARENT / 'state.pkl') == plan['input_sha256'][str(PARENT / 'state.pkl')]
    record = {'status': 'complete', 'completed_utc': now(), 'contract_sha256': sha(STUDY / 'contract.json'),
        'anchors': n, 'common_k': k, 'matrices': {'p30': {'nnz': p30.nnz, 'normalizer': p30norm},
            'mean30_100': {'nnz': mean.nnz, 'normalizer': mean_norm}},
        'p100_memory_and_file_unchanged': True, 'p100_fingerprints': fingerprints,
        'all_saved_values_finite_nonnegative_indices_in_range': True,
        'realized_p30_quantiles': np.quantile(realized, [0, .001, .01, .5, .99, .999, 1]).tolist(),
        'p30_rows_outside1percent': int(np.count_nonzero(abs(realized / 30 - 1) > .01)),
        'conditional_row_mass_range': [float(row_mass.min()), float(row_mass.max())],
        'solver_unchanged': True, 'maximum_pair_error': max_error, 'pair_witnesses': witnesses,
        'files': files, 'seconds': time.monotonic() - started,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'stored_bytes': sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file()),
        'GPU_used': False, 'coordinate_fit_admitted': False, 'final_test_queries_used': False}
    write(STUDY / 'complete.json', record)
    print({key: record[key] for key in ['status', 'seconds', 'peak_RSS_bytes', 'stored_bytes']}, flush=True)


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except BaseException:
        write(STUDY / 'failure.json', {'status': 'failed', 'utc': now(), 'traceback': traceback.format_exc()})
        raise
