"""Independent support, probability and exposure witnesses for the 2M diagnostic."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import xlogy
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
FROZEN = C / 'affinity-native2m-code-v1'
sys.path.insert(0, str(FROZEN))
from common import ROOT, sha256, write_json
from campaign_affinity_diagnostic import gaussian, describe
from campaign_affinity_numerics import raw_solver_witness


def read(path):
    return json.loads(path.read_text())


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError('Changed input: ' + str(path))


def run():
    started = time.monotonic()
    study = C / 'affinity-native2m-v1'
    output = study / 'result-audit.json'
    if output.exists():
        raise FileExistsError(output)
    result, plan = read(study / 'summary.json'), read(study / 'contract.json')
    execution = read(study / 'execution.json')
    if result['status'] != 'complete' or result['gpu_used'] or result['final_test_queries_used']:
        raise ValueError('Unqualified training-only diagnostic')
    checked(study / 'contract.json', result['contract_sha256'])
    checked(study / 'contract.json', execution['contract_sha256'])
    checked(FROZEN / 'manifest.json', execution['manifest_sha256'])
    for name, digest in read(FROZEN / 'manifest.json').items():
        checked(FROZEN / name, digest)
    for name, digest in plan['input_sha256'].items():
        checked(Path(name), digest)
    checked(study / result['per_row_file'], result['per_row_sha256'])
    x = np.load(study / result['per_row_file'], mmap_mode='r')
    if x.shape != (2000000, 18) or not np.isfinite(x).all():
        raise ValueError('Invalid per-row table')
    ranks = [1, 5, 15, 30, 50, 90, 150, 300]
    names = [f'mass_first_{k}' for k in ranks] + ['entropy_perplexity', 'effective_sample_size',
        'rank_at_50pct', 'rank_at_90pct', 'rank_at_95pct', 'mass_in_native_directed15',
        'mass_in_native_symmetric15', 'native15_covered_by_tsne300_fraction',
        'tsne_normalized_joint_row_exposure', 'native_normalized_joint_row_exposure']
    for column, name in enumerate(names):
        measured = describe(x[:, column])
        for key, value in measured.items():
            np.testing.assert_allclose(value, result['columns'][name][key], rtol=0, atol=1e-12)
    curve = np.asarray(result['cumulative_rank_mass'])
    if curve.shape != (300,) or np.any(np.diff(curve) < -1e-12):
        raise ValueError('Invalid cumulative rank curve')
    np.testing.assert_allclose(curve[np.array(ranks)-1], x[:, :8].mean(axis=0), rtol=0, atol=1e-12)
    np.testing.assert_allclose(1-x[:, 14].mean(), result['joint_mass_outside_actual_native_symmetric15_support'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.corrcoef(x[:, 16], x[:, 17])[0, 1], result['joint_exposure_pearson'], rtol=0, atol=1e-12)
    native = np.load(ROOT / 'training/uniform-2000000/graph/neighbors.u32.npy', mmap_mode='r')
    graph = C / 'large-tsne-2m-v1/graph'
    neighbors = np.load(graph / 'neighbors.u32.npy', mmap_mode='r')
    distance = np.load(graph / 'cosine-distance.f32.npy', mmap_mode='r')
    n = len(x)
    indegree = np.bincount(native.ravel(), minlength=n)
    np.testing.assert_array_equal((1+indegree/15)/2, x[:, 17])
    error = np.abs(x[:, 8]/100-1)
    missing = np.rint((1-x[:, 15])*15).astype(int)
    selected = np.unique(np.r_[0, 1, 271, n-1, np.argsort(error)[-16:],
        np.argsort(missing)[-16:], np.random.default_rng(2026101723).choice(n, 128, replace=False)])
    for i in selected:
        ids = neighbors[i]
        p, _ = raw_solver_witness(distance[i], 100)
        cdf = p.cumsum()
        direct = np.array([j in native[i] for j in ids])
        symmetric = np.array([j in native[i] or i in native[j] for j in ids])
        expected = np.r_[cdf[np.array(ranks)-1], np.exp(-xlogy(p, p).sum()),
            1/np.square(p).sum(), [np.searchsorted(cdf, value)+1 for value in [.5, .9, .95]],
            p[direct].sum(), p[symmetric].sum(), direct.sum()/15]
        # Raw witness follows the compiled solver's published arithmetic independently.
        np.testing.assert_allclose(expected, x[i, :16], rtol=2e-6, atol=2e-8)
    # Scan every stored graph edge for selected targets; reconstruct incoming weight
    # without the production bincount accumulation or the live joint-P checkpoint.
    targets = np.unique([0, 1, 271, n-1, int(x[:, 16].argmax())])
    exposure_witnesses = []
    for target in targets:
        incoming = 0.
        count = 0
        for begin in range(0, n, 8192):
            owner, rank = np.nonzero(neighbors[begin:begin+8192] == target)
            if len(owner):
                incoming += float(gaussian(distance[begin+owner], 100)[np.arange(len(owner)), rank].sum())
                count += len(owner)
        expected = (1+incoming)/2
        np.testing.assert_allclose(expected, x[target, 16], rtol=0, atol=1e-10)
        exposure_witnesses.append({'anchor_index': int(target), 'incoming_graph_edges': count,
                                   'reconstructed_exposure': expected})
    if np.count_nonzero(error > .01) != result['rows_entropy_error_over_1percent']:
        raise ValueError('Entropy outlier count mismatch')
    audit = {'status': 'passed', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'summary_sha256': sha256(study / 'summary.json'), 'per_row_sha256': result['per_row_sha256'],
        'contract_sha256': sha256(study / 'contract.json'), 'all_column_summaries_recomputed': True,
        'scalar_raw_probability_and_support_witnesses': selected.tolist(),
        'incoming_exposure_full_graph_witnesses': exposure_witnesses,
        'native_exposure_all_rows_recomputed': True,
        'native_edges_missing_from300': int(missing.sum()),
        'rows_missing_any_native_edge': int(np.count_nonzero(missing)),
        'rows_missing_all15': int(np.count_nonzero(missing == 15)),
        'entropy_outlier_rows_over1percent': np.flatnonzero(error > .01).tolist(),
        'seconds': time.monotonic()-started, 'worker_sha256': sha256(Path(__file__)),
        'live_tsne_state_read': False, 'gpu_used': False, 'final_test_queries_used': False,
        'interpretation': 'Distribution diagnostic only; no fitted support/weight intervention or causal quality claim.'}
    write_json(output, audit)
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
