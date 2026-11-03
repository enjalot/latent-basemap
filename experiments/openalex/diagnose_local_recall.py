"""Diagnostic recall curve after the 4M result; keep the final test sealed."""
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from common import ROOT, sha256, write_json
from score_validation import load_endpoint, map_recall

ENDPOINTS = ['provider', 'uniform-2000000-2d', 'uniform-2000000-3d',
             'uniform-4000000-2d', 'uniform-4000000-3d']
BUDGETS = [15, 30, 50, 100, 250, 500, 1000, 2000, 5000]
LABELS = ['Supplied 2D atlas', '2M training · 2D', '2M training · 3D',
          '4M training · 2D', '4M training · 3D']


def exhaustive_map_witnesses(points, offsets, ids, mass, recall):
    """Independent full distance sort for fixed queries; no spatial tree."""
    refs = points[:250000].astype(np.float64)
    for qi in [0, 1, 271, 4999]:
        distance = np.linalg.norm(refs - points[250000 + qi].astype(np.float64), axis=1)
        ordered = np.sort(distance)
        a, b = int(offsets[qi]), int(offsets[qi + 1])
        for j, budget in enumerate(BUDGETS):
            radius = ordered[budget - 1]
            eps = 8 * np.finfo(np.float64).eps * max(1, radius)
            inner = distance <= radius - eps
            boundary = (distance > radius - eps) & (distance <= radius + eps)
            probability = (budget - inner.sum()) / boundary.sum()
            inclusion = inner[ids[a:b]].astype(float) + boundary[ids[a:b]] * probability
            expected = np.dot(mass[a:b], inclusion) / 15
            np.testing.assert_allclose(recall[qi, j], expected, atol=1e-14, rtol=0)


def run(root=ROOT):
    out = root / 'validation/local-recall-4m'
    out.mkdir(exist_ok=False)
    truth = root / 'validation/source-truth'
    receipt = json.loads((truth / 'complete.json').read_text())
    if receipt['status'] != 'complete' or receipt['final_test_queries_used']:
        raise ValueError('Invalid validation truth')
    contract = {'status': 'registered', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'reason': 'User asks whether 4M is ready and why nearest-neighbor fidelity is lower',
                'scope': 'Diagnostic expansion after observing B250/B2000 validation; no sampler/model selection from these extra budgets',
                'endpoints': ENDPOINTS, 'budgets': BUDGETS, 'source_k': 15,
                'queries': 5000, 'references': 250000, 'final_test_queries_used': False,
                'truth_sha256': sha256(truth / 'complete.json'),
                'code_sha256': sha256(Path(__file__)),
                'scorer_sha256': sha256(Path(__file__).with_name('score_validation.py'))}
    write_json(out / 'contract.json', contract)
    for name, info in receipt['files'].items():
        if sha256(truth / name) != info['sha256']:
            raise ValueError('Source truth changed')
    offsets = np.load(truth / 'offsets.u64.npy')
    ids = np.load(truth / 'reference_indices.u32.npy')
    mass = np.load(truth / 'mass.f64.npy')
    results, data = {}, []
    started = time.monotonic()
    for endpoint in ENDPOINTS:
        points, binding = load_endpoint(root, endpoint)
        if len(points) != 255000 or not np.isfinite(points).all():
            raise ValueError('Invalid map')
        values, ties = map_recall(points[:250000], points[250000:], offsets, ids, mass, 15, BUDGETS)
        exhaustive_map_witnesses(points, offsets, ids, mass, values)
        original = np.load(root / 'validation/scores' / endpoint / 'recall.f64.npy')
        np.testing.assert_array_equal(values[:, [BUDGETS.index(250), BUDGETS.index(2000)]], original)
        if np.any(np.diff(values, axis=1) < -1e-12):
            raise ValueError('Recall must be monotone in candidate budget')
        np.save(out / f'{endpoint}.f64.npy', values)
        results[endpoint] = {'recall': values.mean(axis=0).tolist(), 'binding': binding,
                              'boundary_ties': ties, 'exhaustive_map_witnesses': '4 queries x all9 budgets passed',
                              'recall_sha256': sha256(out / f'{endpoint}.f64.npy')}
        data.append(values)
        print(json.dumps({'endpoint': endpoint, 'budgets': BUDGETS, 'recall': results[endpoint]['recall']}), flush=True)
    # A separate fixed family of all pairwise contrasts at the tightest budget.
    tight = np.stack(data, axis=1)[:, :, 0]
    rng = np.random.default_rng(2026101505)
    boot = np.empty((10000, len(ENDPOINTS)))
    for begin in range(0, len(boot), 100):
        draw = rng.integers(0, len(tight), size=(100, len(tight)))
        boot[begin:begin + 100] = tight[draw].mean(axis=1)
    contrasts = []
    for i, j in combinations(range(len(ENDPOINTS)), 2):
        delta = boot[:, j] - boot[:, i]
        contrasts.append({'from': ENDPOINTS[i], 'to': ENDPOINTS[j], 'budget': 15,
                          'delta': float((tight[:, j] - tight[:, i]).mean()),
                          'family95_ci': np.quantile(delta, [.0025, .9975]).tolist()})
    result = {**contract, 'status': 'complete', 'results': results, 'tight_B15_contrasts': contrasts,
              'uncertainty': '10000 paired query bootstraps;10 B15 contrasts; conditional on weights, no seed variation',
              'wall_seconds': time.monotonic() - started,
              'limitations': ['Provider fitting membership unknown; descriptive external comparison',
                              '3D versus provider2D includes dimension change',
                              '4M has30K updates versus2M15K; support size and training dose both change',
                              'Validation250K references, not full125M retrieval',
                              'Additional budgets are diagnostic, measured after the original results']}
    write_json(out / 'complete.json', result)
    fig, ax = plt.subplots(figsize=(10, 6.4), layout='constrained')
    styles = [('#ba6b11', '-'), ('#6c9a9b', '--'), ('#9991bf', '--'),
              ('#007b7f', '-'), ('#6843af', '-')]
    for endpoint, label, (color, style) in zip(ENDPOINTS, LABELS, styles):
        ax.plot(BUDGETS, results[endpoint]['recall'], label=label, color=color,
                linestyle=style, marker='o', markersize=4, linewidth=2)
    ax.set_xscale('log')
    ax.set_xticks(BUDGETS, [f'{v:,}' for v in BUDGETS])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=.18)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel('Nearest map points inspected (candidate budget)')
    ax.set_ylabel('Source top-15 neighbors recovered')
    ax.set_title('OpenAlex: local-neighbor fidelity across map scales\n5,000 validation queries · 250,000 shared references', pad=14)
    ax.legend(frameon=False, loc='upper left')
    fig.supxlabel('Provider fit membership unknown. 4M also doubles updates. Final test remains sealed.', fontsize=10)
    for suffix in ['png', 'svg']:
        fig.savefig(out / f'recall-curve.{suffix}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    run()
