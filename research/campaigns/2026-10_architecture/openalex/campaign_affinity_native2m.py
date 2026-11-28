"""Compare p100 attraction with the actual native k15 graph on identical 2M rows."""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import signal
import time

import numpy as np
from scipy import sparse
from scipy.special import xlogy
import psutil
from threadpoolctl import threadpool_limits
from openTSNE import _tsne, affinity

from common import ROOT, disk_guard, sha256, write_json
from campaign_affinity_diagnostic import gaussian, stable_oracle, describe, support_mass, qualifications
from campaign_affinity_numerics import raw_solver_witness

C = ROOT / 'research/fidelity-20261017'
STUDY = C / 'affinity-native2m-v1'
RANKS = [1, 5, 15, 30, 50, 90, 150, 300]
COLUMNS = [f'mass_first_{k}' for k in RANKS] + [
    'entropy_perplexity', 'effective_sample_size', 'rank_at_50pct', 'rank_at_90pct',
    'rank_at_95pct', 'mass_in_native_directed15', 'mass_in_native_symmetric15',
    'native15_covered_by_tsne300_fraction', 'tsne_normalized_joint_row_exposure',
    'native_normalized_joint_row_exposure']


def read(path):
    return json.loads(path.read_text())


def guard(started, stage, **detail):
    disk_guard(ROOT, additional=.5 * 2**30)
    if psutil.virtual_memory().available < 16 * 2**30 or psutil.Process().memory_info().rss > 8 * 2**30:
        raise MemoryError('Host resource limit')
    if time.monotonic() - started > 900 or time.time() >= datetime(2026, 10, 18, 0, 25, 27, tzinfo=timezone.utc).timestamp():
        raise TimeoutError('Diagnostic cap or campaign deadline')
    write_json(STUDY / 'progress.json', {'status': stage, 'pid': os.getpid(),
        'updated_utc': datetime.now(timezone.utc).isoformat(), 'seconds': time.monotonic()-started,
        'rss_bytes': psutil.Process().memory_info().rss, **detail})


def qualify():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only environment required')
    plan, execution = read(STUDY / 'contract.json'), read(STUDY / 'execution.json')
    if execution['contract_sha256'] != sha256(STUDY / 'contract.json'):
        raise ValueError('Changed contract')
    manifest = Path(__file__).with_name('manifest.json')
    if sha256(manifest) != execution['manifest_sha256']:
        raise ValueError('Changed code manifest')
    for name, digest in read(manifest).items():
        if sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError('Changed frozen helper')
    for path, digest in plan['input_sha256'].items():
        if sha256(Path(path)) != digest:
            raise ValueError('Changed bound input: ' + path)
    if sha256(Path(_tsne.__file__)) != plan['compiled_tsne_sha256'] or sha256(Path(affinity.__file__)) != plan['affinity_module_sha256']:
        raise ValueError('Changed probability implementation')
    native_graph = ROOT / 'training/uniform-2000000/graph'
    large = C / 'large-tsne-2m-v1'
    native_ids = np.load(native_graph / 'store_rows.u32.npy')
    anchors = np.load(large / 'anchor_store_rows.u32.npy')
    np.testing.assert_array_equal(anchors, native_ids)
    np.testing.assert_array_equal(anchors, np.load(ROOT / 'qualified-selection/pool_store_rows.u32.npy', mmap_mode='r')[:2000000])
    if anchors.shape != (2000000,) or anchors.min() < 260000 or anchors.max() >= 24260000:
        raise ValueError('Unexpected training-only roles')
    native = np.load(native_graph / 'neighbors.u32.npy', mmap_mode='r')
    neighbors = np.load(large / 'graph/neighbors.u32.npy', mmap_mode='r')
    distances = np.load(large / 'graph/cosine-distance.f32.npy', mmap_mode='r')
    if native.shape != (2000000, 15) or neighbors.shape != distances.shape or neighbors.shape != (2000000, 300):
        raise ValueError('Unexpected graph dimensions')
    return plan, anchors, native, neighbors, distances


def native_support(neighbors):
    n, k = neighbors.shape
    directed = sparse.csr_matrix((np.ones(n*k, dtype=np.uint8), np.asarray(neighbors).ravel(),
                                 np.arange(0, (n+1)*k, k)), shape=(n, n))
    directed.sort_indices()
    return directed, ((directed + directed.T) > 0).astype(np.uint8)


def run():
    started = time.monotonic()
    guard(started, 'qualifying')
    plan, anchors, native, neighbors, distances = qualify()
    q = qualifications()
    # Independently enumerate direction/reverse membership on a small graph.
    toy = np.array([[(i+j) % 32 for j in range(1, 16)] for i in range(32)])
    td, tu = native_support(toy)
    expected = np.array([[j in toy[i] for j in range(32)] for i in range(32)])
    np.testing.assert_array_equal(td.toarray(), expected)
    np.testing.assert_array_equal(tu.toarray(), expected | expected.T)
    write_json(STUDY / 'qualification.json', {**q, 'actual_native_graph_builder_oracle': 'passed'})
    guard(started, 'building_native_support')
    directed, union = native_support(native)
    n = len(anchors)
    indegree = np.bincount(np.asarray(native).ravel(), minlength=n)
    table_path = STUDY / 'metrics.f64.npy'
    table = np.lib.format.open_memmap(table_path, mode='w+', dtype=np.float64, shape=(n, len(COLUMNS)))
    incoming, cumulative_sum = np.zeros(n), np.zeros(300)
    for begin in range(0, n, 2048):
        end = min(begin+2048, n)
        if begin % (2048*16) == 0:
            guard(started, 'conditional_probabilities', rows=begin, total=n)
        ids = np.asarray(neighbors[begin:end])
        probabilities = gaussian(distances[begin:end], 100)
        if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
            raise ValueError('Invalid conditional probabilities')
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)
        cumulative = probabilities.cumsum(axis=1)
        table[begin:end, :8] = cumulative[:, np.array(RANKS)-1]
        table[begin:end, 8] = np.exp(-xlogy(probabilities, probabilities).sum(axis=1))
        table[begin:end, 9] = 1 / np.square(probabilities).sum(axis=1)
        for column, mass in enumerate([.5, .9, .95], 10):
            table[begin:end, column] = (cumulative < mass).sum(axis=1) + 1
        table[begin:end, 13] = support_mass(probabilities, ids, directed[begin:end])
        table[begin:end, 14] = support_mass(probabilities, ids, union[begin:end])
        table[begin:end, 15] = support_mass(np.ones_like(probabilities), ids, directed[begin:end]) / 15
        incoming += np.bincount(ids.ravel(), weights=probabilities.ravel(), minlength=n)
        cumulative_sum += cumulative.sum(axis=0)
    table[:, 16] = (1 + incoming) / 2
    table[:, 17] = (1 + indegree / 15) / 2
    np.testing.assert_allclose(table[:, 16:18].mean(axis=0), 1, rtol=0, atol=1e-10)
    if (np.any(table[:, 13] > table[:, 14] + 1e-12) or np.any(table[:, 14] > 1+1e-12)
        or np.any(table[:, 15] < 0) or np.any(table[:, 15] > 1)):
        raise ValueError('Invalid graph support mass or coverage')
    table.flush()
    guard(started, 'independent_witnesses')
    entropy_error = np.abs(table[:, 8] / 100 - 1)
    selected = np.unique(np.r_[0, 1, 271, n-1, np.argsort(entropy_error)[-16:]])
    witnesses = []
    for i in selected:
        ids = np.asarray(neighbors[i])
        p = gaussian(distances[i:i+1], 100)[0]
        direct_mass = sum(p[j] for j, other in enumerate(ids) if other in native[i])
        union_mass = sum(p[j] for j, other in enumerate(ids) if other in native[i] or i in native[other])
        coverage = sum(other in native[i] for other in ids) / 15
        np.testing.assert_allclose([direct_mass, union_mass, coverage], table[i, 13:16], rtol=0, atol=1e-12)
        raw, detail = raw_solver_witness(distances[i], 100)
        np.testing.assert_allclose(raw, p, rtol=0, atol=2e-8)
        stable = stable_oracle(distances[i], 100)
        witnesses.append({'anchor_index': int(i), 'store_row': int(anchors[i]),
            'scalar_native_directed_and_reverse_support': 'passed', 'raw_solver': detail,
            'library_perplexity': float(table[i, 8]),
            'stable_perplexity': float(np.exp(-xlogy(stable, stable).sum())),
            'stable_max_probability_difference': float(np.max(np.abs(stable-p)))})
    guard(started, 'summarizing')
    columns = {name: describe(table[:, j]) for j, name in enumerate(COLUMNS)}
    support_outside = 1 - float(table[:, 14].mean())
    correlation = float(np.corrcoef(table[:, 16], table[:, 17])[0, 1])
    stored = sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file())
    if stored > .5 * 2**30:
        raise RuntimeError('Storage cap')
    write_json(STUDY / 'summary.json', {'status': 'complete', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'contract_sha256': sha256(STUDY / 'contract.json'), 'columns': columns,
        'cumulative_rank_mass': (cumulative_sum / n).tolist(),
        'joint_mass_outside_actual_native_symmetric15_support': support_outside,
        'joint_exposure_pearson': correlation,
        'native_directed_edges': int(directed.nnz), 'native_symmetric_support_edges': int(union.nnz),
        'entropy_relative_error': describe(entropy_error),
        'rows_entropy_error_over_1percent': int(np.count_nonzero(entropy_error > .01)),
        'independent_witnesses': witnesses, 'per_row_file': table_path.name,
        'per_row_sha256': sha256(table_path), 'seconds': time.monotonic()-started,
        'stored_bytes_before_summary': stored, 'final_test_queries_used': False, 'gpu_used': False,
        'scope': 'Same2M training-only rows; conditional p100 on the fitted k300 graph versus the actual native directed k15 graph',
        'joint_interpretation': 'Symmetric-support mass equals the mean conditional mass by algebra; exposure=(1+incoming)/2. Live saved P was not read.',
        'limitations': 'This describes target distributions, not a fitted weighting/support ablation or a proof of a quality improvement.'})
    guard(started, 'complete')


if __name__ == '__main__':
    def interrupted(*unused):
        raise InterruptedError('Diagnostic interrupted; partial artifacts retained')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        with threadpool_limits(limits=4):
            run()
    except Exception as exc:
        write_json(STUDY / 'error.json', {'status': 'failed', 'error': repr(exc),
                    'updated_utc': datetime.now(timezone.utc).isoformat()})
        raise
