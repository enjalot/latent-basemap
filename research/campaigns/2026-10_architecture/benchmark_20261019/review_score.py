"""Manager-side independent arithmetic audit of a persisted benchmark score.

No scorer functions are imported. This reconstructs fractional map membership
from saved strict ranks/tie counts, verifies the full truth denominator and
checks file bindings. It does not replace independent source/map rank witnesses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def reconstruct(offsets, weights, strict, ties, budgets):
    offsets = np.asarray(offsets)
    weights, strict, ties = map(np.asarray, (weights, strict, ties))
    budgets = np.asarray(budgets)
    if (offsets.ndim != 1 or len(offsets) != len(budgets) + 1 or
            offsets[0] != 0 or offsets[-1] != len(weights) or
            np.any(np.diff(offsets) <= 0)):
        raise ValueError('invalid truth CSR')
    if (weights.shape != strict.shape or weights.shape != ties.shape or
            np.any(weights <= 0) or not np.isfinite(weights).all()):
        raise ValueError('invalid truth weights/rank shapes')
    active = strict >= 0
    if np.any(ties[active] < 1) or np.any(ties[~active] != 0):
        raise ValueError('invalid eligible rank intervals')
    recall = np.zeros(budgets.shape, dtype=np.float64)
    coverage = np.zeros(len(budgets), dtype=np.float64)
    for q, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        w, rank, tie = weights[begin:end], strict[begin:end], ties[begin:end]
        if not np.isclose(w.sum(), 15, atol=1e-10, rtol=0):
            raise ValueError('source truth mass is not 15')
        keep = rank >= 0
        coverage[q] = w[keep].sum() / 15
        for b, budget in enumerate(budgets[q]):
            membership = np.clip((int(budget) - rank[keep]) / tie[keep], 0, 1)
            recall[q, b] = np.dot(w[keep], membership) / 15
    return recall, coverage


def audit(summary_path, output_path):
    summary_path = Path(summary_path).resolve()
    summary = json.loads(summary_path.read_text())
    folder = summary_path.parent
    arrays = {name: np.load(folder / relative, allow_pickle=False)
              for name, relative in summary['arrays'].items()}
    for field in ['input_sha256', 'truth_artifact_sha256']:
        for path, digest in summary['identity'][field].items():
            if sha(path) != digest:
                raise ValueError(f'changed score input: {path}')
    recall, coverage = reconstruct(arrays['truth_offsets'], arrays['truth_weights'],
                                   arrays['rank_strictly_closer'], arrays['rank_tie_count'],
                                   arrays['actual_budget'])
    np.testing.assert_allclose(recall, arrays['recall'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(coverage, arrays['coverage'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(coverage + arrays['excluded_mass'], 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(arrays['eligible_but_missed'], coverage[:, None] - recall,
                               atol=1e-12, rtol=0)
    np.testing.assert_array_equal(arrays['actual_budget'],
        np.minimum(arrays['requested_budget'], arrays['eligible_reference_count'][:, None]))
    frac = arrays['scaled_fractions']
    fixed = len(summary['budgets'])
    expected = np.floor(arrays['full_reference_count_after_self_exclusion'][:, None]
                        * frac[None, :] + .5).astype(np.int64)
    np.testing.assert_array_equal(arrays['requested_budget'][:, fixed:], expected)
    category = np.c_[recall[:, 0], recall[:, 1] - recall[:, 0],
                     recall[:, 2] - recall[:, 1], coverage - recall[:, 2], 1 - coverage]
    np.testing.assert_allclose(category, arrays['categories_15_250_2000_beyond_excluded'],
                               atol=1e-12, rtol=0)
    if np.any(recall < -1e-12) or np.any(recall > coverage[:, None] + 1e-12):
        raise ValueError('recall outside eligible truth mass')
    for i, label in enumerate(arrays['budget_labels']):
        np.testing.assert_allclose(recall[:, i].mean(),
            summary['score']['budgets'][str(label)]['mean_recall'], atol=1e-12, rtol=0)
    if len(recall) != summary['score']['queries']:
        raise ValueError('query count mismatch')
    result = {
        'schema': 'benchmark-manager-score-arithmetic-audit-v1', 'status': 'passed',
        'summary_path': str(summary_path), 'summary_sha256': sha(summary_path),
        'comparison_identity': summary['comparison_identity'],
        'queries': len(recall), 'checked_input_and_truth_file_bindings': True,
        'full_source_truth_mass': 15,
        'independent_fractional_rank_membership_reconstruction': True,
        'max_recall_discrepancy': float(np.max(np.abs(recall - arrays['recall']))),
        'checks': ['full source denominator', 'fractional map ties', 'eligibility decomposition',
                   'scaled budget half-up rounding and clipping', 'rank category partition',
                   'summary means', 'input file SHA256'],
        'rank_correctness_scope': 'Uses saved rank intervals; source/map rank witnesses are reviewed separately.',
        'code_sha256': sha(__file__),
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--summary', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    audit(args.summary, args.output)
