"""Synthetic synchronous-stage/order, whole restart and family arithmetic checks."""
import json
import numba
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import monet_feedback_sweeps as m
import audit_monet_feedback_sweeps
from monet_pinned_core import continue_layout

OUT = H/'monet-feedback-sweeps-fixtures-v1'


def run():
    OUT.mkdir(); rng = np.random.default_rng(2026102006); n = 6000
    owner = np.repeat(np.arange(4), 1500).astype(np.int8)
    row = np.repeat(np.arange(n), 14); col = np.concatenate([(i+np.r_[np.arange(1, 8), np.arange(-7, 0)]) % n for i in range(n)])
    g = sparse.csr_matrix((np.tile(np.linspace(.015, 1., 14), n).astype(np.float32), (row, col)), shape=(n, n)); g = ((g+g.T)*.5).tocsr(); g.sort_indices()
    checks = []
    for d in [2, 3]:
        parent = rng.normal(size=(n, d)).astype(np.float32); before = m.digest(parent); outputs = []
        for label, order in [('forward', (0, 1, 2, 3)), ('reverse', (3, 2, 1, 0))]:
            folder = OUT/f'{d}d-{label}'; folder.mkdir()
            points, record = m.fit_case(parent, g, owner, 'graph_two_sweeps', 310, 410, folder, lambda: None, order=order)
            json.dumps(record); assert record['continuation_row_epochs'] == 100*n and record['total_row_epochs_including_parent100'] == 200*n
            assert record['stages'][0]['initial_sha256'] == before and record['stages'][1]['initial_sha256'] == record['stages'][0]['final_sha256']
            assert before == m.digest(parent); outputs.append((points, record, folder))
        np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
        for sweep in range(2): np.testing.assert_array_equal(np.load(outputs[0][2]/f'graph_two_sweeps-sweep{sweep}-local.f32.npy'), np.load(outputs[1][2]/f'graph_two_sweeps-sweep{sweep}-local.f32.npy'))
        folder = OUT/f'{d}d-whole'; folder.mkdir(); actual, record = m.fit_case(parent, g, owner, 'whole_two_sweeps', 310, 410, folder, lambda: None)
        expected = parent.copy()
        for sweep in range(2):
            expected, c = continue_layout(expected, g, 50, 310+100000*sweep, None, lambda: None, negative_range=n, negative_scale=1., adaptation_samples=0)
            np.testing.assert_array_equal(expected, np.load(folder/f'whole_two_sweeps-sweep{sweep}-local.f32.npy'))
        np.testing.assert_array_equal(actual, expected); json.dumps(record)
        checks.append({'dimension': d, 'both50epoch_graph_sweeps_order_invariant_exactly': True, 'second_sweep_uses_first_assembled_output': True,
                       'all_stage_core_context_and_ownership_checks': True, 'whole_restart_matches_independent_two_call_composition': True,
                       'parent_unchanged': before == m.digest(parent), 'records_JSON_serializable': True})
    stats = OUT/'statistics'; stats.mkdir(); m.OUT = stats
    specs = read(H/'monet-feedback-sweeps-prespec-v1.json')['family']['specifications']; values = {d: {} for d in [2, 3]}
    for d in [2, 3]:
        for w in m.WINDOWS:
            values[d][w] = {mode: {panel: {} for panel in m.PANELS} for mode in m.MODES}
            for mode in m.MODES:
                for panel in m.PANELS:
                    base = rng.uniform(.1, .3, (128 if panel == 'regional1m' else 16, 3))
                    for name, offset in zip(m.CASES, [.04, .015, .01, 0., .035]): values[d][w][mode][panel][name] = base+np.array([offset, 0., 0.])
    result = m.analyze(values, specs); json.dumps(result); blocks = []
    for s, reported in zip(specs, result['comparisons']):
        chunks = []
        for w in m.WINDOWS:
            x = values[s['dimension']][w][s['mode']][s['panel']]
            if s['effect'] == 'schedule_by_block_interaction': actual = (x['graph_two_sweeps']-x['graph_block'])-(x['whole_two_sweeps']-x['full_unit'])
            else:
                plus = next(k for k, v in s['coefficients'].items() if v == 1); minus = next(k for k, v in s['coefficients'].items() if v == -1); actual = x[plus]-x[minus]
            chunks.append(actual.mean(0))
        blocks.append(np.stack(chunks)); np.testing.assert_allclose(np.mean(chunks, axis=0), reported['difference'], atol=1e-15, rtol=0)
    delta = np.concatenate(blocks, axis=1); draws = np.indices((4, 4, 4, 4)).reshape(4, -1).T
    np.testing.assert_allclose(delta, np.load(stats/'regional-differences.f64.npy'), atol=1e-15, rtol=0)
    np.testing.assert_array_equal(draws, np.load(stats/'bootstrap-draws.u8.npy'))
    boot = np.stack([sum(delta[j] for j in take)/4 for take in draws]); np.testing.assert_allclose(boot, np.load(stats/'bootstrap-exact-regional.f64.npy'), atol=1e-15, rtol=0)
    intervals = np.quantile(boot, [.025/120, 1-.025/120], axis=0).T
    for i, item in enumerate(result['comparisons']): np.testing.assert_allclose(intervals[3*i:3*i+3], item['family95_intervals'], atol=1e-15, rtol=0)
    assert any(x.get('diagnostic_screen_passed') for x in result['comparisons']) and any(x.get('diagnostic_screen_passed') is False for x in result['comparisons'])
    record = {'status': 'passed', 'utc': now(), 'synthetic_coordinates_and_scores_only': True, 'existing_development_cohort_labels_only': True,
              'actual50epoch_optimizer_checks': checks, 'all120metrics_256draws_interaction_arithmetic_passed': True,
              'sources': {name: sha(__file__.replace('qualify_monet_feedback_sweeps.py', name)) for name in ['monet_feedback_sweeps.py', 'audit_monet_feedback_sweeps.py', 'qualify_monet_feedback_sweeps.py']},
              'files': {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*.npy')}, 'new_corpus_quality_opened': False}
    write(H/'monet-feedback-sweeps-fixtures-v1.json', record)
    print(json.dumps({k: v for k, v in record.items() if k != 'files'}))


if __name__ == '__main__':
    numba.set_num_threads(2)
    with threadpool_limits(limits=2): run()
