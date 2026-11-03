"""Independent saved-array audit of the complete old-query 1M companion."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from audit_validation_preparation import Audit
from fresh_validation_math import subset_truth
from fresh_wide_math import WideWorkflow, NREF, BUDGETS, wide_digest, upstream
from report_policy_comparisons import walk_witnesses


def run(intent_name, report_stage):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); w = WideWorkflow(intent_name); a = Audit()
    assert w.mode == 'development_canary'
    source, evaluation, report = [H/s for s in [w.intent['source_stage'], w.intent['evaluation_stage'], report_stage]]
    for root in [source, evaluation, report]: upstream(w, root); a.stage(root.name)
    summary = read(report/'summary.json'); a.bind(report/'canary-qualification.json', summary['canary_qualification_sha256'])
    qualification = read(report/'canary-qualification.json')
    assert qualification['status'] == 'passed' and not qualification['fresh_queries_opened']
    qualified = {c['recipe_key']: c for c in qualification['checks']}
    assert len(qualified) == len(w.recipes)
    source_queries = 0
    for name in w.populations:
        root = source/name; r = a.receipt(root); walk_witnesses(r)
        positions = a.array(root, 'role-positions.i32.npy'); assert len(positions) >= 16
        original = H/'wide-source-v2'/name
        truth = subset_truth(*[a.array(original, f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']], positions)
        for actual, filename in zip(truth, ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']):
            np.testing.assert_array_equal(actual, a.array(root, filename))
        check = r['truth_qualification']; assert len(check['witnesses']) == 16 and check['exact_source_ID_and_weight_parity']
        assert check['maximum_weight_difference'] <= 1e-14
        mainroot = H/w.main.intent['source_stage']/name; mr = a.receipt(mainroot)
        for filename in ['query-family.npy', 'query-rows.u32.npy', 'role-positions.i32.npy', 'labels.json']:
            a.bind(mainroot/filename, mr['files'][filename]); a.bind(root/filename, r['files'][filename])
            assert sha(mainroot/filename) == sha(root/filename)
        assert r['temporary_disk_vector_bytes'] == 0; source_queries += len(positions)
    for recipe in w.recipes:
        guard(); k = recipe['recipe_key']; q = qualified[k]
        assert q['wide_recipe_sha256'] == wide_digest(recipe) and q['main_recipe_sha256'] == recipe['main_recipe_sha256']
        assert q['references'] == NREF and q['bit_exact'] and q['queries'] >= 16
        name, d, label = recipe['name'], recipe['dimension'], recipe['label']; case = f'{name}-{d}d'
        root = evaluation/case/label; r = a.receipt(root); walk_witnesses(r)
        positions = a.array(source/name, 'role-positions.i32.npy')
        old = w.array(recipe['reference_and_development_coordinates'])
        np.testing.assert_array_equal(a.array(root, 'query-coordinates.f32.npy'), old[NREF+positions])
        mainroot = H/w.main.intent['evaluation_stage']/case/label
        np.testing.assert_array_equal(a.array(root, 'query-coordinates.f32.npy'), a.array(mainroot, 'query-coordinates.f32.npy'))
        values = a.array(root, 'recall.f64.npy')
        if recipe['kind'] == 'static':
            expected = w.array(recipe['development_scores'])[positions]
        else:
            fine = a.array(root, 'fine-recall.f64.npy')
            np.testing.assert_array_equal(fine, w.array(recipe['development_fine_scores'])[positions])
            np.testing.assert_array_equal(a.array(root, 'route.u8.npy'), w.array(recipe['reference_and_development_route'])[NREF+positions])
            expected = np.empty_like(values)
            for j, budget in enumerate(BUDGETS):
                level = recipe['policy'][str(budget)]
                expected[:, j] = fine[:, [15, 250].index(budget)] if level == 'exclusive_fine' else a.array(evaluation/case/level, 'recall.f64.npy')[:, j]
        np.testing.assert_array_equal(values, expected)
        np.testing.assert_array_equal(a.array(root, 'transition-delta.f64.npy'), np.diff(values, axis=1))
        assert r['same_main_query_coordinates_bitexact'] and r['placement_seconds'] == 0
    for p, digest in w.bindings.items(): a.bind(p, digest)
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'mode': w.mode, 'source_queries_replayed': source_queries, 'wide_recipe_descriptors_qualified': len(w.recipes),
        'coordinate_route_score_truth_and_cohort_replays_bitexact': True, 'independent_full_distance_witness_receipts_verified': True,
        'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'), 'fresh_queries_opened': False,
        'scope': 'All saved old-query outputs and source/score witness receipts audited. No fresh inference or nomination.'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--intent-name', required=True); p.add_argument('--report-stage', required=True)
    args = p.parse_args()
    with threadpool_limits(limits=2): run(args.intent_name, args.report_stage)
