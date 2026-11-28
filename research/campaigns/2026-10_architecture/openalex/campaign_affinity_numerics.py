"""Bound the training-affinity effect of the observed perplexity solver misses."""
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import time
import numpy as np
from scipy.special import xlogy
from common import ROOT, sha256, write_json, disk_guard
from campaign_affinity_diagnostic import gaussian, stable_oracle, describe, CAMPAIGN, GRAPH

STUDY = CAMPAIGN / 'affinity-numerics-v1'


def raw_solver_witness(distances, target):
    squared = np.square(np.asarray(distances, dtype=np.float64))
    low, high, tau = -math.inf, math.inf, 1.
    for iteration in range(200):
        w = math.sqrt(tau) * np.exp(-.5 * tau * squared)
        raw_sum = float(w.sum())
        adjusted_sum = raw_sum + np.finfo(np.float64).eps
        proxy_entropy = .5 * tau * float(np.dot(w / adjusted_sum, squared)) + math.log(adjusted_sum) - .5 * math.log(tau)
        difference = proxy_entropy - math.log(target)
        if abs(difference) <= 1e-8:
            break
        if difference > 0:
            low = tau
            tau = tau * 2 if math.isinf(high) else (tau + high) / 2
        else:
            high = tau
            tau = tau / 2 if math.isinf(low) else (tau + low) / 2
    return w / raw_sum, {'iterations': iteration + 1,
        'epsilon_over_raw_sum': np.finfo(np.float64).eps / raw_sum,
        'computed_entropy': proxy_entropy,
        'actual_entropy': float(-xlogy(w / raw_sum, w / raw_sum).sum())}


def run():
    started = time.monotonic()
    STUDY.mkdir(exist_ok=False)
    parent = CAMPAIGN / 'affinity-diagnostic-v1'
    original = json.loads((parent / 'summary.json').read_text())
    graph = json.loads((GRAPH / 'complete.json').read_text())
    contract = {'registered_utc': datetime.now(timezone.utc).isoformat(),
        'parent_summary_sha256': sha256(parent / 'summary.json'),
        'worker_sha256': sha256(Path(__file__)),
        'diagnostic_helper_sha256': sha256(Path(__file__).with_name('campaign_affinity_diagnostic.py')),
        'common_sha256': sha256(Path(__file__).with_name('common.py')),
        'scope': 'training-only numerical diagnostic; completed fits unchanged',
        'transformation': 'sqrt(d**2 - min(d**2)) per row; same normalized Gaussian at fixed precision in exact arithmetic',
        'bound': 'mean conditional total variation bounds symmetrized joint total variation; no embedding-quality bound',
        'storage_cap_gib': .05, 'cpu_threads': 4, 'maximum_seconds': 300,
        'final_test_queries_used': False}
    write_json(STUDY / 'contract.json', contract)
    if original['status'] != 'complete' or sha256(GRAPH / 'cosine-distance.f32.npy') != graph['files']['cosine-distance.f32.npy']:
        raise ValueError('Changed or incomplete source')
    distances = np.load(GRAPH / 'cosine-distance.f32.npy', mmap_mode='r')
    results = {}
    for perplexity in [30, 100]:
        k = perplexity * 3
        rows = np.empty((len(distances), 4))
        for begin in range(0, len(distances), 2048):
            disk_guard(ROOT, additional=.05 * 2**30)
            if time.monotonic() - started > 300:
                raise RuntimeError('Elapsed cap')
            end = min(begin + 2048, len(distances))
            d = np.array(distances[begin:end, :k], dtype=np.float64)
            q = gaussian(d, perplexity)
            squared = np.square(d)
            centered = gaussian(np.sqrt(squared - squared.min(axis=1, keepdims=True)), perplexity)
            rows[begin:end, 0] = .5 * np.abs(q - centered).sum(axis=1)
            rows[begin:end, 1] = np.max(np.abs(q - centered), axis=1)
            rows[begin:end, 2] = np.exp(-xlogy(q, q).sum(axis=1))
            rows[begin:end, 3] = np.exp(-xlogy(centered, centered).sum(axis=1))
        np.testing.assert_allclose(rows[:, 3], perplexity, atol=2e-6, rtol=0)
        prior = parent / original['results'][str(perplexity)]['per_row_file']
        if sha256(prior) != original['results'][str(perplexity)]['per_row_sha256']:
            raise ValueError('Changed parent per-row diagnostic')
        np.testing.assert_array_equal(rows[:, 2], np.load(prior, mmap_mode='r')[:, 8])
        selected = np.unique(np.r_[0, 1, 271, len(rows) - 1,
            np.flatnonzero(np.abs(rows[:, 2] / perplexity - 1) > .001),
            np.argsort(rows[:, 0])[-16:]])
        checks = []
        for i in selected:
            d = np.asarray(distances[i, :k], dtype=np.float64)
            centered = gaussian(np.sqrt(np.square(d) - np.square(d).min())[None], perplexity)[0]
            oracle = stable_oracle(d, perplexity)
            np.testing.assert_allclose(centered, oracle, atol=2e-8, rtol=0)
            q, detail = raw_solver_witness(d, perplexity)
            np.testing.assert_allclose(q, gaussian(d[None], perplexity)[0], atol=2e-8, rtol=0)
            checks.append({'anchor_index': int(i), **detail,
                'stable_oracle_max_abs_error': float(np.max(np.abs(centered - oracle)))})
        path = STUDY / f'p{perplexity}-differences.f64.npy'
        np.save(path, rows)
        results[str(perplexity)] = {'columns': ['conditional_total_variation', 'max_probability_difference', 'original_perplexity', 'centered_perplexity'],
            'conditional_total_variation': describe(rows[:, 0]),
            'joint_total_variation_upper_bound': float(rows[:, 0].mean()),
            'maximum_centered_relative_perplexity_error': float(np.max(np.abs(rows[:, 3] / perplexity - 1))),
            'independent_witnesses': checks, 'per_row_sha256': sha256(path)}
    write_json(STUDY / 'summary.json', {'status': 'complete', 'contract_sha256': sha256(STUDY / 'contract.json'),
        'seconds': time.monotonic() - started, 'results': results,
        'completed_utc': datetime.now(timezone.utc).isoformat(), 'final_test_queries_used': False})
    print(json.dumps({p: {'joint_TV_upper_bound': r['joint_total_variation_upper_bound'],
        'witnesses_passed': len(r['independent_witnesses'])} for p, r in results.items()}, indent=2), flush=True)


if __name__ == '__main__':
    run()
