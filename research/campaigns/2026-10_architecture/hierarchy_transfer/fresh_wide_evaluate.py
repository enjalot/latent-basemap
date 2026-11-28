"""Score 1M-reference companion using main validation query coordinates once."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from fresh_wide_math import WideWorkflow, BUDGETS, NREF, upstream
from fresh_validation_math import upstream as main_upstream
from score_math import map_recall, audit
from scaled_math import view_scores


def one(w, recipe, source, out, scores):
    tick = time.monotonic(); name, d, label = recipe['name'], recipe['dimension'], recipe['label']
    case = f'{name}-{d}d'; folder = out/case/label; folder.mkdir(parents=True)
    root = source/name; positions = w.local_array(root, 'role-positions.i32.npy')
    truth = [w.local_array(root, f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    mainroot = H/w.main.intent['evaluation_stage']/case/label; mainr = w.receipt(mainroot)
    assert mainr['mode'] == w.mode and mainr['recipe_key'] == recipe['recipe_key']
    queries = w.local_array(mainroot, 'query-coordinates.f32.npy')
    assert len(queries) == len(positions)
    oldpoints = w.array(recipe['reference_and_development_coordinates']); reference = oldpoints[:NREF]
    if w.mode == 'development_canary': np.testing.assert_array_equal(queries, oldpoints[NREF+positions])
    start = time.monotonic(); checks = []
    if recipe['kind'] == 'static':
        values, ties = map_recall(reference, queries, *truth, workers=2, budgets=BUDGETS)
        witness = audit(reference, queries, *truth, values, count=min(32, len(queries)), budgets=BUDGETS)
        checks.append({'ties': ties, 'full_distance_witnesses': witness})
        if w.mode == 'development_canary': np.testing.assert_array_equal(values, w.array(recipe['development_scores'])[positions])
    else:
        assert recipe['kind'] == 'fine_parent_policy'
        route = w.local_array(mainroot, 'route.u8.npy')
        reference_route = w.array(recipe['reference_and_development_route'])[:NREF]
        if w.mode == 'development_canary':
            np.testing.assert_array_equal(route, w.array(recipe['reference_and_development_route'])[NREF+positions])
        fine, coverage, seen = np.empty((len(queries), 2)), np.empty(len(queries)), np.zeros(len(queries), np.uint8)
        for window in range(16):
            guard(); qids, refs = np.flatnonzero(route == window), np.flatnonzero(reference_route == window)
            if not len(qids): continue
            fine[qids], coverage[qids], check = view_scores(refs, reference[refs], qids, queries[qids], *truth, global_references=NREF)
            seen[qids] += 1; checks.append({'window': window, **check})
        assert np.all(seen == 1)
        values = np.empty((len(queries), len(BUDGETS)))
        for j, budget in enumerate(BUDGETS):
            level = recipe['policy'][str(budget)]
            values[:, j] = fine[:, [15, 250].index(budget)] if level == 'exclusive_fine' else scores[(case, level)][:, j]
        if w.mode == 'development_canary': np.testing.assert_array_equal(fine, w.array(recipe['development_fine_scores'])[positions])
        for f, a in [('fine-recall.f64.npy', fine), ('source-coverage.f64.npy', coverage), ('route.u8.npy', route)]: np.save(folder/f, a)
    seconds = time.monotonic()-start
    assert values.shape == (len(queries), 5) and np.isfinite(values).all()
    assert np.all((values >= -1e-13) & (values <= 1+1e-13))
    os.link(mainroot/'query-coordinates.f32.npy', folder/'query-coordinates.f32.npy')
    np.save(folder/'recall.f64.npy', values); transition = np.diff(values, axis=1)
    np.save(folder/'transition-delta.f64.npy', transition)
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'mode': w.mode, 'recipe_key': recipe['recipe_key'],
        'name': name, 'dimension': d, 'label': label, 'kind': recipe['kind'], 'references': NREF, 'queries': len(queries),
        'budgets': BUDGETS, 'scoring_checks': checks, 'source_receipt_sha256': w.bind(root/'complete.json'),
        'main_evaluation_receipt_sha256': w.bind(mainroot/'complete.json'), 'same_main_query_coordinates_bitexact': True,
        'development_coordinate_route_and_score_replay_bitexact': w.mode == 'development_canary',
        'placement_seconds': 0., 'score_seconds': seconds, 'reused_main_placement_seconds': mainr['placement_seconds'],
        'cost_scope': 'Incremental companion score cost; query placement reused from main validation once. Reference fit/search/projection and payload remain bound in frozen cost basis.',
        'transitions': [{'from_budget': a, 'to_budget': b, 'gain_fraction': float(np.mean(transition[:, j] > 1e-13)),
            'loss_fraction': float(np.mean(transition[:, j] < -1e-13)), 'delta_mean': float(transition[:, j].mean()),
            'delta_quantiles': np.quantile(transition[:, j], [0, .05, .5, .95, 1]).tolist()}
            for j, (a, b) in enumerate(zip(BUDGETS[:-1], BUDGETS[1:]))],
        'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick})
    scores[(case, label)] = values
    return {'recipe_key': recipe['recipe_key'], 'seconds': time.monotonic()-tick, 'receipt_sha256': sha(folder/'complete.json')}


def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); w = WideWorkflow(intent_name)
    write(out/'intent.json', w.intent)
    source = H/w.intent['source_stage']; upstream(w, source)
    main_upstream(w.main, H/w.main.intent['evaluation_stage'])
    records, scores = [], {}; ordered = sorted(w.recipes, key=lambda r: r['kind'] != 'static')
    with threadpool_limits(limits=2):
        for recipe in ordered:
            records.append(one(w, recipe, source, out, scores))
            write(out/'progress.json', {'status': 'wide_query_scoring', 'utc': now(), 'complete': len(records), 'total': len(ordered)})
    write(out/'bindings.json', w.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'mode': w.mode, 'seconds': time.monotonic()-tick,
        'intent_sha256': w.intent_sha, 'bindings_sha256': sha(out/'bindings.json'), 'recipes': records,
        'fresh_quality_opened': w.mode == 'fresh', 'query_placement_reused_bitexact': True})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--intent-name', required=True); run(p.parse_args().intent_name)
