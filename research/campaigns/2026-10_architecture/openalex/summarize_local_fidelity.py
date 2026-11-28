"""Close out the completed study and add diagnostic 12M recall on validation only."""
from datetime import datetime, timezone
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

BUDGETS = [15, 30, 50, 100, 250, 500, 1000, 2000]


def exhaustive_witnesses(points, offsets, ids, mass, values):
    """Full distance sorts, including extra queries receiving fractional tie credit."""
    refs = points[:250000].astype(np.float64)
    fractional = np.flatnonzero(np.any(abs(values * 15 - np.rint(values * 15)) > 1e-10, axis=1))
    queries = sorted(set([0, 1, 271, 4999] + fractional[:4].tolist()))
    for qi in queries:
        distance = np.linalg.norm(refs - points[250000 + qi].astype(np.float64), axis=1)
        ordered = np.sort(distance)
        a, b = int(offsets[qi]), int(offsets[qi + 1])
        for j, budget in enumerate(BUDGETS):
            radius = ordered[budget - 1]
            eps = 8 * np.finfo(np.float64).eps * max(1, radius)
            inside = distance <= radius - eps
            boundary = (distance > radius - eps) & (distance <= radius + eps)
            credit = (budget - inside.sum()) / boundary.sum()
            inclusion = inside[ids[a:b]].astype(float) + boundary[ids[a:b]] * credit
            np.testing.assert_allclose(values[qi, j], np.dot(mass[a:b], inclusion) / 15,
                                       atol=1e-14, rtol=0)
    return {'status': 'passed', 'query_indices': queries, 'budgets': BUDGETS,
            'fractional_credit_query_indices': fractional[:4].tolist()}


def run(root=ROOT):
    started = time.monotonic()
    out = root / 'validation/local-fidelity-closeout-20261017'
    out.mkdir(exist_ok=False)
    study = root / 'research/local-fidelity-v1'
    truth = root / 'validation/source-truth'
    inputs = {'placement': study / 'placement/complete.json',
              'dose': study / 'dose/comparison.json', 'truth': truth / 'complete.json'}
    receipts = {k: json.loads(p.read_text()) for k, p in inputs.items()}
    for receipt in receipts.values():
        if receipt['status'] != 'complete' or receipt['final_test_queries_used']:
            raise ValueError('Incomplete receipt or use of sealed final test')
    pairs = [(a, f'uniform-12000000-{d}d') for d in [2, 3]
             for a in ['provider-direct', f'uniform-4000000-{d}d-direct']]
    contract = {'status': 'registered', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'purpose': 'Status closeout: audit saved placement scores and add diagnostic 12M curve',
                'budgets': BUDGETS, 'source_k': 15, 'references': 250000, 'queries': 5000,
                'final_test_queries_used': False, 'B15_contrast_family': pairs,
                'input_receipts': {k: {'path': str(p), 'sha256': sha256(p)} for k, p in inputs.items()},
                'code_sha256': sha256(Path(__file__)),
                'scorer_sha256': sha256(Path(__file__).with_name('score_validation.py'))}
    write_json(out / 'contract.json', contract)
    arrays = []
    for name in ['offsets.u64.npy', 'reference_indices.u32.npy', 'mass.f64.npy']:
        if sha256(truth / name) != receipts['truth']['files'][name]['sha256']:
            raise ValueError('Changed source truth')
        arrays.append(np.load(truth / name))
    results, values = {}, {}
    for label in ['placement', 'dose']:
        receipt = receipts[label]
        if receipt['budgets'] != BUDGETS:
            raise ValueError('Different map budgets')
        for name, result in receipt['results'].items():
            path = study / label / f'{name}-recall.f64.npy'
            if sha256(path) != result['recall_sha256']:
                raise ValueError('Changed per-query recall')
            data = np.load(path)
            np.testing.assert_allclose(data.mean(axis=0), result['recall'], atol=1e-14, rtol=0)
            results[name] = {'recall': result['recall'], 'recall_path': str(path),
                             'recall_sha256': result['recall_sha256']}
            values[name] = data
            if label == 'placement':
                coordinates = study / label / f'{name}-coordinates.f32.npy'
                if sha256(coordinates) != result['coordinates_sha256']:
                    raise ValueError('Changed placement coordinates')
                results[name]['exhaustive_witnesses'] = exhaustive_witnesses(
                    np.load(coordinates), *arrays, data)
                results[name]['unique_reference_positions'] = result['unique_reference_positions']
    for dimension in [2, 3]:
        name = f'uniform-12000000-{dimension}d'
        points, binding = load_endpoint(root, name)
        if points.shape != (255000, dimension) or not np.isfinite(points).all():
            raise ValueError('Invalid 12M projection')
        data, ties = map_recall(points[:250000], points[250000:], *arrays, 15, BUDGETS)
        witnesses = exhaustive_witnesses(points, *arrays, data)
        original = root / 'validation/scores' / name
        saved = json.loads((original / 'complete.json').read_text())
        if sha256(original / 'recall.f64.npy') != saved['recall_sha256']:
            raise ValueError('Changed registered score')
        np.testing.assert_array_equal(data[:, [4, 7]], np.load(original / 'recall.f64.npy'))
        path = out / f'{name}-recall.f64.npy'
        np.save(path, data)
        results[name] = {'recall': data.mean(axis=0).tolist(), 'recall_path': str(path),
                         'recall_sha256': sha256(path), 'binding': binding,
                         'map_ties': ties, 'exhaustive_witnesses': witnesses,
                         'original_B250_B2000_reproduced_exactly': True}
        values[name] = data
        print(json.dumps({'endpoint': name, 'recall': results[name]['recall']}), flush=True)
    for data in values.values():
        if data.shape != (5000, len(BUDGETS)) or not np.isfinite(data).all():
            raise ValueError('Invalid recall shape or value')
        if np.any(np.diff(data, axis=1) < -1e-12) or np.any(data < 0) or np.any(data > 1 + 1e-12):
            raise ValueError('Invalid recall bounds or monotonicity')
    delta = np.stack([values[b][:, 0] - values[a][:, 0] for a, b in pairs], axis=1)
    rng = np.random.default_rng(2026101701)
    boot = np.empty((10000, len(pairs)))
    for i in range(0, len(boot), 100):
        draw = rng.integers(0, len(delta), size=(100, len(delta)))
        boot[i:i + 100] = delta[draw].mean(axis=1)
    contrasts = [{'from': a, 'to': b, 'budget': 15, 'delta': float(delta[:, i].mean()),
                  'family95_ci': np.quantile(boot[:, i], [.025 / len(pairs), 1 - .025 / len(pairs)]).tolist()}
                 for i, (a, b) in enumerate(pairs)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True, layout='constrained')
    for dimension, ax in zip([2, 3], axes):
        curves = [('provider-direct', 'Supplied 2D atlas', '#a76713', '-'),
                  (f'uniform-4000000-{dimension}d-direct', '4M / 30K updates', '#007b7f', '-'),
                  (f'uniform-4000000-{dimension}d-mode30_tau005_nojitter', '4M + mode placement', '#007b7f', '--'),
                  (f'uniform-12000000-{dimension}d', '12M / 90K updates', '#6843af', '-')]
        for name, label, color, style in curves:
            ax.plot(BUDGETS, results[name]['recall'], label=label, color=color,
                    linestyle=style, marker='o', markersize=3, linewidth=2)
        ax.set_xscale('log')
        ax.set_xticks([15, 50, 250, 1000, 2000], ['15', '50', '250', '1,000', '2,000'])
        ax.set_ylim(0, .75)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.18)
        ax.set_title(f'Our {dimension}D models')
        ax.set_xlabel('Nearest map points inspected')
        ax.legend(frameon=False, fontsize=9, loc='upper left')
    axes[0].set_ylabel('Source top-15 neighbors recovered')
    fig.suptitle('Offline mode placement improves tight recall but loses wider recovery', fontsize=14)
    fig.supxlabel('5,000 validation queries · 250,000 shared references · final test sealed\n'
                  '12M changes both support and updates. Provider fitting membership unknown. Mode omits jitter.', fontsize=9)
    for suffix in ['png', 'svg']:
        fig.savefig(out / f'local-fidelity.{suffix}', dpi=180)
    plt.close(fig)
    write_json(out / 'complete.json', {**contract, 'status': 'complete', 'results': results,
               'B15_contrasts': contrasts, 'wall_seconds': time.monotonic() - started,
               'uncertainty': '10,000 paired-query bootstraps; four B15 contrasts; conditional on fitted seeds',
               'limitations': ['Diagnostic extension after previous validation results; not a new selection rule',
                               '12M changes both training support and successful updates',
                               'Provider fitting membership unknown; external comparison',
                               'Validation against 250K references; not full125M retrieval'],
               'figures': {s: sha256(out / f'local-fidelity.{s}') for s in ['png', 'svg']}})
    print(json.dumps({'status': 'complete', 'path': str(out), 'B15_contrasts': contrasts}), flush=True)


if __name__ == '__main__':
    run()
