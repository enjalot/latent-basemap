"""Compare predeclared cosine-rate branches with the same-dose constant controls."""
import json
from datetime import datetime, timezone
from pathlib import Path
import time
import numpy as np
from common import ROOT, sha256, write_json
from campaign_score import evaluate, BUDGETS

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def score_one(dimension, total):
    branch = CAMPAIGN / f'anneal/cosine-{dimension}d/u{total:07d}'
    receipt = json.loads((branch / 'complete.json').read_text())
    points = branch / 'evaluation.f32.npy'
    if receipt['status'] != 'complete' or sha256(points) != receipt['files'][points.name]:
        raise ValueError('Invalid annealed projection')
    if not (branch / 'score.json').exists():
        evaluate(np.load(points), branch, {'type': 'cosine_rate', 'dimension': dimension,
            'total_updates': total, 'fit_receipt_sha256': sha256(branch / 'complete.json')})


def compare():
    records = []
    deltas = []
    for dimension in [2, 3]:
        for total in [150000, 200000]:
            branch = CAMPAIGN / f'anneal/cosine-{dimension}d/u{total:07d}'
            base = CAMPAIGN / f'dose/constant-{dimension}d/u{total:07d}'
            if not (branch / 'score.json').exists():
                continue
            receipts = [json.loads((p / 'score.json').read_text()) for p in [base, branch]]
            values = []
            for folder, receipt in zip([base, branch], receipts):
                if receipt['final_test_queries_used'] or receipt['budgets'] != BUDGETS:
                    raise ValueError('Invalid scoring scope')
                path = folder / 'recall.f64.npy'
                if sha256(path) != receipt['recall_sha256']:
                    raise ValueError('Changed score array')
                values.append(np.load(path))
            delta = values[1] - values[0]
            deltas.append(delta)
            mean = delta.mean(axis=0)
            macro_min = min(float(np.min(np.array(receipts[1]['cohort_macro'][field]) - receipts[0]['cohort_macro'][field]))
                            for field in ['field', 'type', 'decade'])
            records.append({'dimension': dimension, 'total_updates': total,
                'constant_recall': receipts[0]['recall'], 'cosine_recall': receipts[1]['recall'],
                'delta': mean.tolist(), 'minimum_cohort_macro_delta': macro_min,
                'minimum_B250_B2000_delta': float(mean[[4, 7]].min()),
                'score_receipts': {str(p): sha256(p / 'score.json') for p in [base, branch]}})
    if not records:
        return
    # The registered family contains four branches x three reported budgets,
    # even when only an interim subset has completed.
    delta = np.stack(deltas, axis=1)[:, :, [0, 4, 7]]
    rng = np.random.default_rng(2026101703)
    boot = np.empty((10000, len(records), 3))
    for begin in range(0, len(boot), 100):
        draw = rng.integers(0, 5000, size=(100, 5000))
        boot[begin:begin + 100] = delta[draw].mean(axis=1)
    for i, result in enumerate(records):
        ci = np.quantile(boot[:, i], [.025 / 12, 1 - .025 / 12], axis=0).T
        result['B15_B250_B2000_family95_ci'] = ci.tolist()
        result['practical_screen_passed'] = bool(result['delta'][0] >= .01 and ci[0, 0] > 0 and
            result['minimum_B250_B2000_delta'] >= -.005 and result['minimum_cohort_macro_delta'] >= -.01)
    write_json(CAMPAIGN / 'anneal/comparison.json', {'status': 'complete' if len(records) == 4 else 'interim',
        'contrasts': records, 'registered_family_size': 12, 'budgets': BUDGETS,
        'uncertainty': '10K paired-query bootstrap; family12; conditional on fitted seeds; adaptive study is development evidence',
        'final_test_queries_used': False, 'contract_sha256': sha256(CAMPAIGN / 'anneal-contract.json')})


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dimension', type=int, choices=[2, 3])
    parser.add_argument('--total', type=int, choices=[150000, 200000])
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    if args.watch:
        plan = json.loads((CAMPAIGN / 'anneal-contract.json').read_text())
        deadline = datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp()
        while time.time() < deadline:
            complete = 0
            for dimension in [2, 3]:
                for total in [150000, 200000]:
                    folder = CAMPAIGN / f'anneal/cosine-{dimension}d/u{total:07d}'
                    if (folder / 'score.json').exists():
                        complete += 1
                    elif (folder / 'complete.json').exists():
                        score_one(dimension, total)
                        compare()
                        complete += 1
            write_json(CAMPAIGN / 'anneal/scoring-progress.json', {'status': 'complete' if complete == 4 else 'watching',
                'completed_scores': complete, 'updated_utc': datetime.now(timezone.utc).isoformat()})
            if complete == 4:
                break
            time.sleep(5)
    else:
        if args.dimension is None or args.total is None:
            parser.error('Provide --watch or both --dimension and --total')
        score_one(args.dimension, args.total)
        compare()
