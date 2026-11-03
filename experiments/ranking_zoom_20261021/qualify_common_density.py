"""Actual-input admission and native-output replay for the density correction."""
import json
from pathlib import Path
import numpy as np
from .bootstrap import ROOT, OLD, sha, write
from .common_density import load_inputs, calculate, bind, COUNTS, metrics


def run():
    identities = []
    for count in COUNTS:
        _, _, _, _, _, ci, _, _ = load_inputs(count)
        identities.append(ci)
    rejected = False
    try:
        load_inputs(524288)
    except AssertionError:
        rejected = True
    assert rejected
    rp = OLD/'reports/openalex2m-density-1m-score-manager-output-review-v1.json'
    accepted = json.loads(rp.read_text())
    assert accepted['status'] == 'passed' and not accepted['failures']
    sp = Path(accepted['summary']['path'])
    assert bind(sp) == accepted['summary']
    saved = json.loads(sp.read_text())
    old_spec = json.loads((OLD/'jobs/specs/openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-v2.json').read_text())
    inputs = old_spec['bindings']
    def a(name):
        record = inputs[name]
        assert sha(record['path']) == record['sha256']
        return np.load(record['path'], mmap_mode='r', allow_pickle=False)
    q, refs = a('dev_queries.npy')[:8], a('projection.npy')[:1000000]
    qi, ri = a('dev_queries.stable_ids.npy')[:8], a('proj_4m.stable_ids.npy')[:1000000]
    arrays = {}
    for name, relative in saved['arrays'].items():
        assert sha(sp.parent/relative) == saved['array_artifacts'][name]['sha256']
        arrays[name] = np.load(sp.parent/relative, mmap_mode='r', allow_pickle=False)
    end = int(arrays['truth_offsets'][8])
    truth = dict(offsets=arrays['truth_offsets'][:9], ids=arrays['truth_ids'][:end],
                 weights=arrays['truth_weights'][:end],
                 query_ids_sha256=metrics.array_sha256(np.asarray(qi, np.int64)),
                 reference_ids_set_sha256=metrics.array_sha256(np.sort(np.asarray(ri, np.int64))))
    result = calculate(q, refs, qi, ri, truth, {})
    for name in ('recall', 'coverage', 'actual_budget', 'map_top15_reference_ids', 'map_top15_distance_squared'):
        np.testing.assert_array_equal(result[name], arrays[name][:8])
    for name in ('rank_strictly_closer', 'rank_tie_count'):
        np.testing.assert_array_equal(result[name], arrays[name][:end])
    output = ROOT/'reports/common-density-qualification-v2.json'
    assert not output.exists()
    write(output, dict(status='passed', corrected_panel_identities=identities,
        unsupported_prefix_rejected=True, historical_summary=bind(sp), historical_review=bind(rp),
        replay=dict(queries=8, reference_rows=1000000, all_six_recall_budgets_bitwise_equal=True,
                    every_truth_rank_interval_bitwise_equal=True, exact_top15_ids_and_distances=True),
        scorer=bind(Path(__file__).with_name('common_density.py')),
        sealed_test_opened=False, source_vectors_read=False))
    print(json.dumps(dict(status='passed', output=str(output))))


if __name__ == '__main__':
    run()
