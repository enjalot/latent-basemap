"""Training-only support and numerical audit of the existing t-SNE affinities."""
from datetime import datetime, timezone
from pathlib import Path
import gc
import importlib.metadata
import json
import math
import os
import pickle
import time

import numpy as np
from scipy import sparse
from scipy.special import xlogy
import psutil
from openTSNE import _tsne, affinity
from common import ROOT, disk_guard, sha256, write_json

CAMPAIGN = ROOT / 'research/fidelity-20261017'
STUDY = CAMPAIGN / 'affinity-diagnostic-v1'
GRAPH = CAMPAIGN / 'tsne-graph'
RANKS = [1, 5, 15, 30, 50, 90, 150, 300]
COLUMNS = [f'mass_first_{k}' for k in RANKS] + [
    'entropy_perplexity', 'effective_sample_size', 'rank_at_50pct',
    'rank_at_90pct', 'rank_at_95pct', 'mass_in_symmetric15_support',
    'normalized_joint_row_exposure']


def gaussian(distances, perplexity, threads=4):
    return np.asarray(_tsne.compute_gaussian_perplexity(
        np.ascontiguousarray(distances, dtype=np.float64),
        np.array([perplexity], dtype=np.float64), num_threads=threads))


def stable_oracle(distances, perplexity):
    """Independent entropy solve with shifted exponents to avoid underflow."""
    squared = np.square(np.asarray(distances, dtype=np.float64))
    squared -= squared.min()
    lo, hi, beta = 0., math.inf, 1.
    for _ in range(200):
        weights = np.exp(-beta * squared)
        weights /= weights.sum()
        entropy = -float(xlogy(weights, weights).sum())
        if abs(entropy - math.log(perplexity)) < 1e-11:
            return weights
        if entropy > math.log(perplexity):
            lo = beta
            beta = beta * 2 if math.isinf(hi) else (beta + hi) / 2
        else:
            hi = beta
            beta = (beta + lo) / 2
    return weights


def support(neighbors, k):
    n = len(neighbors)
    directed = sparse.csr_matrix((np.ones(n * k, dtype=np.uint8),
        np.asarray(neighbors[:, :k]).ravel(), np.arange(0, (n + 1) * k, k)),
        shape=(n, n))
    return ((directed + directed.T) > 0).astype(np.float64)


def support_mass(probabilities, neighbors, union):
    n, k = probabilities.shape
    rows = sparse.csr_matrix((probabilities.ravel(), neighbors.ravel(),
        np.arange(0, (n + 1) * k, k)), shape=union.shape)
    return np.asarray(rows.multiply(union).sum(axis=1)).ravel()


def qualifications():
    rng = np.random.default_rng(2026101716)
    distances = np.sort(rng.uniform(.02, .5, size=(8, 90)), axis=1)
    library = gaussian(distances, 30)
    oracle = np.array([stable_oracle(row, 30) for row in distances])
    error = float(np.max(np.abs(library - oracle)))
    np.testing.assert_allclose(library, oracle, atol=2e-8, rtol=0)
    n = 32
    vectors = rng.normal(size=(n, 4))
    pairwise = np.linalg.norm(vectors[:, None] - vectors[None], axis=2)
    np.fill_diagonal(pairwise, np.inf)
    neighbors = np.argsort(pairwise, axis=1)[:, :15]
    distances = np.take_along_axis(pairwise, neighbors, axis=1)
    probabilities = gaussian(distances, 5)
    directed = np.zeros((n, n))
    directed[np.arange(n)[:, None], neighbors] = probabilities
    api = affinity.joint_probabilities_nn(neighbors, distances, [5], n_jobs=4)
    np.testing.assert_allclose(api.toarray(), (directed + directed.T) / (2 * n),
        atol=1e-15, rtol=0)
    union = support(neighbors, 3)
    expected = np.array([sum(probabilities[i, rank] for rank, j in enumerate(neighbors[i])
        if j in neighbors[i, :3] or i in neighbors[j, :3]) for i in range(n)])
    np.testing.assert_allclose(support_mass(probabilities, neighbors, union), expected,
        atol=1e-15, rtol=0)
    return {'status': 'passed', 'independent_entropy_solver_max_abs_error': error,
        'joint_symmetrization_oracle': 'passed', 'reverse_edge_support_oracle': 'passed'}


def describe(values):
    return {'mean': float(values.mean()), 'min': float(values.min()),
        'p01': float(np.quantile(values, .01)), 'p10': float(np.quantile(values, .1)),
        'median': float(np.median(values)), 'p90': float(np.quantile(values, .9)),
        'p99': float(np.quantile(values, .99)), 'max': float(values.max())}


def run():
    started = time.monotonic()
    STUDY.mkdir(exist_ok=False)
    gr = json.loads((GRAPH / 'complete.json').read_text())
    anchor_path = ROOT / 'research/local-fidelity-v1/placement/anchor_store_rows.u32.npy'
    pool_path = ROOT / 'qualified-selection/pool_store_rows.u32.npy'
    qualified = json.loads((pool_path.parent / 'complete.json').read_text())
    binding = {'status': 'registered', 'registered_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'all training anchors; no development/final queries or map scores',
        'anchors': gr['anchors'], 'graph_receipt_sha256': sha256(GRAPH / 'complete.json'),
        'qualified_receipt_sha256': sha256(pool_path.parent / 'complete.json'),
        'anchor_store_sha256': gr['anchor_ids_sha256'], 'perplexities': [30, 100],
        'neighbors_per_perplexity': '3 * perplexity', 'rank_cutoffs': RANKS,
        'distance_semantics': 'saved cosine distance; squared internally by openTSNE',
        'metrics_scope': 'conditional probabilities before symmetrization; joint exposure and support checked against saved P',
        'comparison_limit': '291556-anchor k15 support is not the native 2M k15 graph',
        'selection_rule': 'descriptive diagnostic; no automatic fit or quality promotion',
        'cpu_threads': 4, 'maximum_seconds': 900, 'storage_limit_gib': .2,
        'minimum_available_host_gib': 16, 'minimum_free_disk_gib': 150,
        'worker_sha256': sha256(Path(__file__)), 'common_sha256': sha256(Path(__file__).with_name('common.py')),
        'openTSNE_version': importlib.metadata.version('openTSNE'),
        'affinity_module_sha256': sha256(Path(affinity.__file__)),
        'compiled_tsne_sha256': sha256(Path(_tsne.__file__)),
        'source_review_url': 'https://raw.githubusercontent.com/pavlin-policar/openTSNE/v1.0.4/openTSNE/_tsne.pyx',
        'final_test_queries_used': False}
    write_json(STUDY / 'contract.json', binding)
    if gr['status'] != 'complete' or qualified['status'] != 'passed':
        raise ValueError('Unqualified inputs')
    for filename in ['neighbors.u32.npy', 'cosine-distance.f32.npy']:
        if sha256(GRAPH / filename) != gr['files'][filename]:
            raise ValueError('Changed graph input')
    if sha256(anchor_path) != binding['anchor_store_sha256']:
        raise ValueError('Changed anchor identities')
    if sha256(pool_path) != qualified['files'][pool_path.name]['sha256']:
        raise ValueError('Changed qualified training identities')
    anchors = np.load(anchor_path)
    np.testing.assert_array_equal(anchors, np.load(pool_path, mmap_mode='r')[:len(anchors)])
    if np.min(anchors) < 260000 or np.max(anchors) >= 24260000:
        raise ValueError('Anchor outside the training-only store role')
    neighbors = np.load(GRAPH / 'neighbors.u32.npy', mmap_mode='r')
    distances = np.load(GRAPH / 'cosine-distance.f32.npy', mmap_mode='r')
    n = len(anchors)
    if neighbors.shape != (n, 300) or distances.shape != (n, 300):
        raise ValueError('Unexpected graph shape')
    qualification = qualifications()
    write_json(STUDY / 'qualification.json', qualification)
    union = support(neighbors, 15)
    deadline = datetime.fromisoformat(json.loads((CAMPAIGN / 'contract.json').read_text())['deadline_utc'].replace('Z', '+00:00')).timestamp()
    def guard():
        disk_guard(ROOT, additional=.2 * 2**30)
        if psutil.virtual_memory().available < 16 * 2**30:
            raise RuntimeError('Host memory floor')
        if time.monotonic() - started > 900 or time.time() >= deadline:
            raise RuntimeError('Elapsed window or campaign deadline')
    results = {}
    curves = {}
    for perplexity in [30, 100]:
        k = 3 * perplexity
        table = np.empty((n, len(COLUMNS)), dtype=np.float64)
        incoming = np.zeros(n)
        cumulative_sum = np.zeros(k)
        for begin in range(0, n, 2048):
            guard()
            end = min(begin + 2048, n)
            ids = np.asarray(neighbors[begin:end, :k])
            probs = gaussian(distances[begin:end, :k], perplexity)
            if not np.isfinite(probs).all() or np.any(probs < 0):
                raise ValueError('Invalid conditional probability')
            np.testing.assert_allclose(probs.sum(axis=1), 1., atol=1e-12, rtol=0)
            cumulative = np.cumsum(probs, axis=1)
            table[begin:end, :len(RANKS)] = cumulative[:, np.minimum(RANKS, k) - 1]
            table[begin:end, 8] = np.exp(-xlogy(probs, probs).sum(axis=1))
            table[begin:end, 9] = 1 / np.square(probs).sum(axis=1)
            for column, mass in enumerate([.5, .9, .95], 10):
                table[begin:end, column] = (cumulative < mass).sum(axis=1) + 1
            table[begin:end, 13] = support_mass(probs, ids, union[begin:end])
            incoming += np.bincount(ids.ravel(), weights=probs.ravel(), minlength=n)
            cumulative_sum += cumulative.sum(axis=0)
            if begin % (2048 * 16) == 0:
                write_json(STUDY / 'progress.json', {'status': 'conditional_affinities',
                    'perplexity': perplexity, 'rows': end, 'pid': os.getpid(),
                    'updated_utc': datetime.now(timezone.utc).isoformat()})
        table[:, 14] = (1 + incoming) / 2
        del incoming
        guard()
        fitted = CAMPAIGN / 'tsne' / f'p{perplexity}-2d-s0'
        receipt = json.loads((fitted / 'complete.json').read_text())
        if receipt['graph_sha256'] != binding['graph_receipt_sha256'] or receipt['status'] != 'complete':
            raise ValueError('Saved fit has another affinity graph')
        if sha256(fitted / 'state.pkl') != receipt['checkpoint_sha256']:
            raise ValueError('Changed saved fit state')
        with (fitted / 'state.pkl').open('rb') as f:
            saved = pickle.load(f)
        P = saved['embedding'].affinities.P
        np.testing.assert_allclose(np.asarray(P.sum(axis=1)).ravel() * n,
            table[:, 14], atol=1e-10, rtol=1e-10)
        joint_support_mass = float(P.multiply(union).sum())
        np.testing.assert_allclose(joint_support_mass, table[:, 13].mean(), atol=1e-12, rtol=0)
        pair_error = 0.
        for i in [0, 1, 271, n - 1]:
            q_i = gaussian(distances[i:i + 1, :k], perplexity)[0]
            for rank in [0, 14, k - 1]:
                j = int(neighbors[i, rank])
                reverse = np.flatnonzero(neighbors[j, :k] == i)
                q_reverse = 0. if not len(reverse) else gaussian(distances[j:j + 1, :k], perplexity)[0, reverse[0]]
                expected = (q_i[rank] + q_reverse) / (2 * n)
                actual = float(P[i, j])
                np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-10)
                pair_error = max(pair_error, abs(actual - expected))
        del P, saved
        gc.collect()
        entropy_error = np.abs(table[:, 8] / perplexity - 1)
        witness_rows = np.unique(np.r_[0, 1, 271, n - 1, np.argsort(entropy_error)[-16:]])
        oracle_results = []
        for i in witness_rows:
            lib = gaussian(distances[i:i + 1, :k], perplexity)[0]
            stable = stable_oracle(distances[i, :k], perplexity)
            oracle_results.append({'anchor_index': int(i), 'store_row': int(anchors[i]),
                'library_perplexity': float(table[i, 8]),
                'stable_oracle_perplexity': float(np.exp(-xlogy(stable, stable).sum())),
                'max_abs_probability_difference': float(np.max(np.abs(lib - stable)))})
        path = STUDY / f'p{perplexity}-metrics.f64.npy'
        np.save(path, table)
        curves[str(perplexity)] = (cumulative_sum / n).tolist()
        results[str(perplexity)] = {'columns': {name: describe(table[:, j]) for j, name in enumerate(COLUMNS)},
            'joint_mass_outside_symmetric15_support': 1 - joint_support_mass,
            'entropy_relative_error': describe(entropy_error),
            'rows_entropy_error_over_1e_minus3': int((entropy_error > 1e-3).sum()),
            'rows_entropy_error_over_1percent': int((entropy_error > .01).sum()),
            'saved_joint_marginal_and_support_replay': 'passed', 'saved_P_pair_witness_count': 12,
            'saved_P_pair_witness_max_abs_error': pair_error,
            'saved_fit_receipt_sha256': sha256(fitted / 'complete.json'),
            'saved_fit_state_sha256': receipt['checkpoint_sha256'],
            'independent_oracle_witnesses': oracle_results,
            'per_row_file': path.name, 'per_row_sha256': sha256(path)}
        del table
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for p, values in curves.items():
        ax.plot(np.arange(1, len(values) + 1), values, label=f't-SNE perplexity {p}')
    ax.plot(np.arange(1, 301), np.minimum(np.arange(1, 301) / 15, 1),
        '--', color='0.4', label='Uniform first 15 (same anchor graph)')
    ax.axvline(15, color='0.7', linewidth=.8)
    ax.set(xscale='log', xlabel='Neighbor rank within the 291,556 training anchors',
        ylabel='Mean cumulative conditional probability', ylim=(0, 1.02),
        title='Training affinity support before symmetrization')
    ax.legend(loc='lower right')
    fig.text(.5, .015, 'Descriptive support audit; the native 2M training graph has different neighbors.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    for extension in ['png', 'svg']:
        fig.savefig(STUDY / f'conditional-support.{extension}', dpi=160)
    plt.close(fig)
    guard()
    summary = {'status': 'complete', 'contract_sha256': sha256(STUDY / 'contract.json'),
        'qualification_sha256': sha256(STUDY / 'qualification.json'),
        'completed_utc': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - started, 'anchors': n,
        'symmetric15_directed_edges': int(union.nnz),
        'results': results, 'conditional_cumulative_mean': curves,
        'final_test_queries_used': False}
    write_json(STUDY / 'summary.json', summary)
    write_json(STUDY / 'progress.json', {'status': 'complete', 'pid': os.getpid(),
        'updated_utc': summary['completed_utc'], 'seconds': summary['seconds']})
    print(json.dumps({'status': 'complete', 'seconds': summary['seconds'],
        'perplexities': {p: {'mass_first15': r['columns']['mass_first_15']['mean'],
            'outside_symmetric15': r['joint_mass_outside_symmetric15_support'],
            'entropy_error_over_1percent': r['rows_entropy_error_over_1percent']}
            for p, r in results.items()}}, indent=2), flush=True)


if __name__ == '__main__':
    run()
