"""Rescore fixed recipes on the retained control's common reference population."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from fresh_incumbent_math import Strong
from fresh_validation_math import upstream, BUDGETS, key, recipe_digest
from score_math import map_recall, audit
from scaled_math import view_scores

def save(folder, values, seconds, placement_seconds, checks, **extra):
    folder.mkdir(parents=True)
    np.save(folder/'recall.f64.npy', values)
    transition = np.diff(values, axis=1)
    r = {'status': 'complete', 'utc': now(), 'queries': len(values), 'references': 217782,
        'budgets': BUDGETS, 'placement_seconds': placement_seconds, 'score_seconds': seconds, 'checks': checks,
        'transitions': [{'from_budget': a, 'to_budget': b, 'gain_fraction': float(np.mean(transition[:, j] > 1e-13)),
            'loss_fraction': float(np.mean(transition[:, j] < -1e-13)), 'delta_mean': float(transition[:, j].mean()),
            'delta_quantiles': np.quantile(transition[:, j], [0, .05, .5, .95, 1]).tolist()}
            for j, (a, b) in enumerate(zip(BUDGETS[:-1], BUDGETS[1:]))],
        'files': {'recall.f64.npy': sha(folder/'recall.f64.npy')},
        'cost_scope': 'Common-population query scoring only. Placement reused from this frozen run; retained placement phase times mix dimensions and qualification, so isolated cost is null. Full lifecycle cost remains in contract.', **extra}
    write(folder/'complete.json', r)
    return r

def score(reference, points, truth):
    values, ties = map_recall(reference, points, *truth, workers=2, budgets=BUDGETS)
    witness = audit(reference, points, *truth, values, count=min(32, len(points)), budgets=BUDGETS)
    return values, {'ties': ties, 'full_distance_witnesses': witness}

def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); s = Strong(intent_name); w = s.w
    native, nr = s.upstream('native'); local, lr = s.upstream('local'); cond, cr = s.upstream('conditional')
    source, sr = s.upstream('source'); assert sr['source_rebuild_qualified']
    truth = [s.old_array(native, f, True) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    refs = s.old_array(H/'incumbent-roles-v2/openalex', 'original-reference-positions.i32.npy')
    if s.mode == 'fresh':
        evaluation = H/w.intent['evaluation_stage']; upstream(w, evaluation)
    else: evaluation = None
    records, scores = [], {}
    for d in [2, 3]:
        guard(); case = f'openalex-{d}d'
        retained_path = Path(s.catalog['controls'][str(d)])
        old = s.old_array(retained_path.parent, retained_path.name, True)
        new = s.old_array(local if d == 2 else cond, 'selected085-2d.f32.npy' if d == 2 else 'selected-3d.f32.npy', True)
        start = time.monotonic(); values, checks = score(old[:s.nref], new, truth)
        if s.mode == 'development_canary':
            np.testing.assert_array_equal(values, s.old_array(H/'incumbent-evaluation-v3'/case, 'retained-incumbent-recall.f64.npy')[s.positions])
        folder = out/case/'retained_incumbent'
        save(folder, values, time.monotonic()-start, None, checks,
            retained_scores_bitexact=s.mode == 'development_canary')
        records.append({'case': case, 'label': 'retained_incumbent', 'receipt_sha256': sha(folder/'complete.json')})
        scores[(case, 'retained_incumbent')] = values
        recipes = sorted([r for r in w.recipes if r['name'] == 'openalex' and r['dimension'] == d], key=lambda r: r['kind'] != 'static')
        for recipe in recipes:
            label = recipe['label']; allpoints = w.array(recipe['reference_and_development_coordinates'])
            if s.mode == 'development_canary':
                points = allpoints[recipe['development_query_slice'][0]+s.positions]; placement_seconds = None
            else:
                current = evaluation/case/label
                points = w.local_array(current, 'query-coordinates.f32.npy')
                placement_seconds = w.receipt(current)['placement_seconds']
            start = time.monotonic()
            if recipe['kind'] == 'static':
                values, checks = score(allpoints[refs], points, truth)
                if s.mode == 'development_canary':
                    expected = s.old_array(H/'incumbent-evaluation-v3'/case, label+'-recall.f64.npy')[s.positions]
                    np.testing.assert_array_equal(values, expected)
            else:
                oldroute = w.array(recipe['reference_and_development_route'])
                route = oldroute[262144+s.positions] if s.mode == 'development_canary' else w.local_array(evaluation/case/label, 'route.u8.npy')
                reference_route = oldroute[refs]
                fine, coverage, seen, checks = np.empty((len(points), 2)), np.empty(len(points)), np.zeros(len(points), np.uint8), []
                for window in range(16):
                    qids = np.flatnonzero(route == window).astype(np.int32)
                    if not len(qids): continue
                    selected = np.flatnonzero(reference_route == window).astype(np.int32)
                    fine[qids], coverage[qids], witness = view_scores(selected, allpoints[refs[selected]], qids, points[qids],
                        *truth, global_references=s.nref)
                    seen[qids] += 1; checks.append({'window': window, **witness})
                assert np.all(seen == 1) and np.all(fine <= coverage[:, None]+1e-13)
                values = np.empty((len(points), 4))
                for j, budget in enumerate(BUDGETS):
                    level = recipe['policy'][str(budget)]
                    values[:, j] = fine[:, [15, 250].index(budget)] if level == 'exclusive_fine' else scores[(case, level)][:, j]
                # Canary independently replays full-original-reference fine
                # scores as well; common truth is always recomputed, not sliced.
                if s.mode == 'development_canary':
                    from fresh_validation_math import subset_truth
                    oldtruth = [w.local_array(H/'source-search-v1/openalex', f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
                    fulltruth = subset_truth(*oldtruth, s.positions); replay = np.empty_like(fine)
                    for window in range(16):
                        qids = np.flatnonzero(route == window).astype(np.int32)
                        if len(qids):
                            selected = np.flatnonzero(oldroute[:262144] == window).astype(np.int32)
                            replay[qids], _, _ = view_scores(selected, allpoints[selected], qids, points[qids], *fulltruth)
                    np.testing.assert_array_equal(replay, w.array(recipe['development_fine_scores'])[s.positions])
            folder = out/case/label
            save(folder, values, time.monotonic()-start, placement_seconds, checks, recipe_key=key(recipe),
                recipe_sha256=recipe_digest(recipe), kind=recipe['kind'],
                common_static_scores_bitexact=s.mode == 'development_canary' and recipe['kind'] == 'static')
            scores[(case, label)] = values
            records.append({'case': case, 'label': label, 'receipt_sha256': sha(folder/'complete.json')})
            write(out/'progress.json', {'status': 'common_population_scoring', 'utc': now(), 'case': case, 'recipe': label})
    s.finish(out, seconds=time.monotonic()-tick, queries=len(s.positions), records=records,
        retained_scores_bitexact=s.mode == 'development_canary', common_source_truth_recomputed=True,
        scope='Fixed217782-reference intersection. Source15 truth recomputed over this population. All candidates and retained controls share source queries/references. Multi-view policies retain global denominator15.')

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--intent-name', required=True)
    with threadpool_limits(limits=2): run(p.parse_args().intent_name)
