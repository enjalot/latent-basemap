"""Paired teacher comparisons on the unchanged fitted-node diagnostic panel."""
from .common import *
import numpy as np
import sys
from experiments.benchmark_20261019.review_development_reports import bootstrap


def load(name):
    path = ROOT/'reports/training-probe'/name/'summary.json'
    summary = read(path)
    assert summary['status'] == 'complete' and summary['self_exclusion_exact']
    prep = read(summary['preparation']['path'])
    assert bind(summary['preparation']['path']) == summary['preparation']
    groups = np.load(prep['query_ids']['path'])
    values = {}
    for method, record in summary['records'].items():
        arrays = {}
        for key in ('recall', 'truth_offsets', 'truth_ids', 'truth_weights', 'rank_strictly_closer', 'rank_tie_count', 'actual_budget'):
            b = record['arrays'][key]
            assert bind(b['path']) == b
            arrays[key] = np.load(b['path'])
        rows = np.repeat(np.arange(len(groups)), np.diff(arrays['truth_offsets']))
        expected = np.empty_like(arrays['recall'])
        for j in range(expected.shape[1]):
            credit = arrays['truth_weights']*np.clip((arrays['actual_budget'][rows, j]-arrays['rank_strictly_closer'])/arrays['rank_tie_count'], 0, 1)
            expected[:, j] = np.bincount(rows, weights=credit, minlength=len(groups))/15
        np.testing.assert_allclose(expected, arrays['recall'], atol=2e-15, rtol=0)
        values[method] = expected
    return path, summary, groups, values


def run(tag):
    rp = ROOT/'registrations'/f'{tag}-probe-comparison-v1.json'
    reg = read(rp)
    cp, control, groups, old = load(reg['control'])
    records = []
    for name in reg['candidates']:
        path, summary, ids, values = load(name)
        np.testing.assert_array_equal(ids, groups)
        assert summary['preparation'] == control['preparation']
        methods = {}
        for method, recall in values.items():
            difference = recall-old[method]
            methods[method] = dict(global_recall=recall.mean(axis=0).tolist(), difference=difference.mean(axis=0).tolist(),
                ci95=[bootstrap(difference[:, j], groups).tolist() for j in range(3)])
        records.append(dict(name=name, report=bind(path), methods=methods))
    write(ROOT/'reports'/f'{tag}-probe-comparison-v1.json', dict(status='complete', records=records,
        control=bind(cp), mode=control['mode'], independent_fractional_rank_arithmetic_replayed=True,
        bootstrap=control['bootstrap'], registration=bind(rp), source=bind(Path(__file__)), completed_utc=now()))
    print('PAIRED TRAINING PROBE', tag, flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
