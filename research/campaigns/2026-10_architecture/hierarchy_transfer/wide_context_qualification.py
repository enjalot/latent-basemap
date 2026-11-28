"""Actual prefix membership and old-score replay before larger context admission."""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from context_source import memberships
from wide_context_math import bound, local_truth, sparse_scores, fixture, OLD, NREF, NQ
from context_budget_math import decomposition, witness


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'wide-context-budget-intent-v1.json')
    write(out/'intent.json', intent)
    pure = fixture()
    records = []
    for name in intent['panels']:
        training = read(H/'training-panels-v1'/name/'complete.json')
        assert training['rows'] == 262144 and training['dim'] > 0
        global_source = H/'wide-source-v2'/name
        gr = read(global_source/'complete.json')
        assert gr['training_receipt_sha256'] == sha(H/'training-panels-v1'/name/'complete.json')
        roles = H/'wide-roles-v2'/name
        role = read(roles/'complete.json')
        assert role['training_receipt_sha256'] == gr['training_receipt_sha256']
        assert gr['extra_role_receipt_sha256'] == sha(roles/'complete.json')
        nn = bound(global_source, 'small-nearest.i32.npy', gr, mmap=True)
        truth = tuple(bound(H/'source-search-v1'/name, f) for f in
                      ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy'])
        for d in intent['dimensions']:
            guard()
            key = f'{name}-{d}d'
            parent, old, budget = (H/stage/key for stage in ['parent-maps-v2', 'context-source-v1', 'context-budget-decomposition-v1'])
            owner = bound(parent, 'owner.i16.npy')
            oldprimary, target, random = memberships(owner, nn[:OLD], 202610181710)
            newprimary, newtarget, newrandom = memberships(owner, nn[OLD:NREF], 202610182400)
            for label, values in [('target', target), ('random', random)]:
                np.testing.assert_array_equal(values, bound(old, f'{label}-route.i16.npy'))
            wideroute = H/'wide-zoom-neighbors-v2'/key
            wr = read(wideroute/'complete.json')
            assert sha(wideroute/'route.u8.npy') == wr['route_sha256']
            route = np.load(wideroute/'route.u8.npy')
            np.testing.assert_array_equal(route[:OLD], oldprimary)
            np.testing.assert_array_equal(route[OLD:NREF], newprimary)
            oldroute = H/'zoom-neighbors-v1'/key
            assert sha(oldroute/'route.u8.npy') == read(oldroute/'complete.json')['route_sha256']
            np.testing.assert_array_equal(route[NREF:], np.load(oldroute/'route.u8.npy')[OLD:])
            oldviews = bound(H/'zoom-evaluation-v1'/key, 'per-view-raw.f32.npy')
            br = read(budget/'complete.json')
            budgets = br['budgets']
            old_scores = {label: bound(budget, f'{label}-recall.f64.npy', br) for label in ['exclusive', 'target', 'random']}
            windows = []
            for w in [0, 15]:
                primary = np.flatnonzero(oldprimary == w)
                qids = np.flatnonzero(route[NREF:] == w)
                chosen = qids[np.unique(np.linspace(0, len(qids)-1, min(4, len(qids))).astype(int))]
                assert len(chosen) > 0
                queries = oldviews[OLD+chosen]
                baseline, check = sparse_scores(oldviews[primary], queries,
                    local_truth(primary, chosen, truth, nref=NREF), budgets)
                np.testing.assert_array_equal(baseline, old_scores['exclusive'][chosen])
                part = old/f'w{w:02d}'
                positions = bound(part, 'extra-positions.i32.npy')
                oldpoints = bound(H/'context-evaluation-v1'/key, f'w{w:02d}-extra-union.f32.npy')
                arms = {}
                for label, assignment in [('target', target), ('random', random)]:
                    mask = assignment[positions] == w
                    ids = np.r_[primary, positions[mask]]
                    points = np.concatenate([oldviews[primary], oldpoints[mask]])
                    local = local_truth(ids, chosen, truth, nref=NREF)
                    result = decomposition(points, queries, *local, len(primary), budgets)
                    np.testing.assert_array_equal(result[0], old_scores[label][chosen])
                    assert (baseline-result[1]).min() >= -2e-13
                    checked = witness(points, queries, *local, len(primary), budgets, result[:4], count=len(chosen))
                    arms[label] = {'old8budget_scores_bitexact': True, 'full_distance_witness': checked}
                windows.append({'window': w, 'query_rows': chosen.tolist(), 'exclusive_replay': check, 'arms': arms})
            records.append({'name': name, 'dimension': d, 'prefix_target_random_and_primary_bitexact': True,
                            'full_new_primary_membership_bitexact': True, 'query_routes_bitexact': True,
                            'minimum_full_primary_view_population': int(np.bincount(route[:NREF], minlength=16).min()),
                            'new_target_random_eligible_IDs_equal': bool(np.array_equal(newtarget >= 0, newrandom >= 0)),
                            'actual_windows': windows})
            write(out/'progress.json', {'status': 'wide_context_input_qualification', 'utc': now(), 'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'pure_fixtures': pure, 'actual_cases': records, 'actual_windows': sum(len(v['actual_windows']) for v in records),
          'new_reference_quality_scored': False,
          'runtime_gates_remaining': 'New extra-neighbor CPU/GPU agreement and actual new-input placement parity; source and projection first-case runtime/RSS checks.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
