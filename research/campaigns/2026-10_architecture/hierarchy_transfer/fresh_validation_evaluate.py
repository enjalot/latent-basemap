"""Insert only validation queries into fixed maps; replay old results first."""
import argparse
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha
from fresh_validation_math import Workflow, BUDGETS, key, upstream
from projection import project
from scaled_math import placement_check, view_scores
from score_math import map_recall, audit
from fresh_static_composition import ordered_recipes, query_coordinates


def qualified_placement(coordinates, nn, cosine):
    # rdist has an explicit mutable-array signature in the qualified legacy
    # runtime, even when references stay numerically fixed. Never pass a
    # read-only mmap through ascontiguousarray (which can return it unchanged).
    coordinates = np.array(coordinates, dtype=np.float32, order='C', copy=True)
    chosen, expected, witness = placement_check(coordinates, nn, cosine)
    points = project(coordinates, nn, cosine, batch=256, parallel=True)
    np.testing.assert_array_equal(points[chosen], expected)
    return points, {**witness, 'production_batch256_bit_exact': True}


def one(w, recipe, source, out, scores):
    tick = time.monotonic(); name, d, label = recipe['name'], recipe['dimension'], recipe['label']
    case = f'{name}-{d}d'; folder = out/case/label; folder.mkdir(parents=True)
    root = source/name
    sr = w.receipt(root)
    positions = w.local_array(root, 'role-positions.i32.npy')
    ip = w.local_array(root, 'truth-indptr.i64.npy')
    ids = w.local_array(root, 'truth-indices.i32.npy')
    mass = w.local_array(root, 'truth-weights.f64.npy')
    oldpoints = w.array(recipe['reference_and_development_coordinates'])
    lo, hi = recipe['reference_slice']
    reference = oldpoints[lo:hi]
    assert len(reference) == recipe['reference_rows']
    newpoints = np.empty((len(positions), d), np.float32)
    placement, scoring = [], []
    t = time.monotonic()
    if recipe['kind'] == 'static' and recipe.get('composition'):
        newpoints, check = query_coordinates(w, recipe, out)
        placement.append(check)
        placement_seconds = time.monotonic()-t
        t = time.monotonic()
        values, ties = map_recall(reference, newpoints, ip, ids, mass, workers=2, budgets=BUDGETS)
        witness = audit(reference, newpoints, ip, ids, mass, values, count=min(32, len(newpoints)), budgets=BUDGETS)
        scoring.append({'ties': ties, 'full_distance_witnesses': witness})
        score_seconds = time.monotonic()-t
        assert np.all(np.diff(values, axis=1) >= -1e-13)
        if w.mode == 'development_canary':
            np.testing.assert_array_equal(values, w.array(recipe['development_scores'])[positions])
    elif recipe['kind'] == 'static':
        search = root/f"support{recipe['support_prefix_rows']}"
        nn = w.local_array(search, 'nearest.i32.npy'); cosine = w.local_array(search, 'cosine.f64.npy')
        newpoints, check = qualified_placement(w.array(recipe['support_coordinates']), nn, cosine)
        placement.append(check)
        placement_seconds = time.monotonic()-t
        t = time.monotonic()
        values, ties = map_recall(reference, newpoints, ip, ids, mass, workers=2, budgets=BUDGETS)
        witness = audit(reference, newpoints, ip, ids, mass, values, count=min(32, len(newpoints)), budgets=BUDGETS)
        scoring.append({'ties': ties, 'full_distance_witnesses': witness})
        score_seconds = time.monotonic()-t
        if w.mode == 'development_canary':
            np.testing.assert_array_equal(values, w.array(recipe['development_scores'])[positions])
    elif recipe['kind'] == 'fine_parent_policy':
        local_source = root/f'{d}d-{label}'
        route = w.local_array(local_source, 'route.u8.npy')
        reference_route = w.array(recipe['reference_and_development_route'])[lo:hi]
        fine = np.empty((len(positions), 2), np.float64)
        coverage = np.empty(len(positions), np.float64)
        placement_seconds, score_seconds = 0., 0.
        for window in recipe['windows']:
            guard(); number = window['window']; search = local_source/f'w{number:02d}'
            qids = w.local_array(search, 'assigned.i32.npy')
            np.testing.assert_array_equal(qids, np.flatnonzero(route == number))
            if not len(qids):
                placement.append({'window': number, 'queries': 0}); continue
            t = time.monotonic()
            points, check = qualified_placement(w.array(window['raw_coordinates']),
                w.local_array(search, 'nearest.i32.npy'), w.local_array(search, 'cosine.f64.npy'))
            newpoints[qids] = points
            placement_seconds += time.monotonic()-t
            placement.append({'window': number, 'queries': len(qids), **check})
            t = time.monotonic()
            refs = np.flatnonzero(reference_route == number).astype(np.int32)
            values, cover, witness = view_scores(refs, reference[refs], qids, points, ip, ids, mass,
                                                  global_references=len(reference))
            fine[qids] = values; coverage[qids] = cover
            score_seconds += time.monotonic()-t
            scoring.append({'window': number, **witness})
        np.save(folder/'fine-recall.f64.npy', fine); np.save(folder/'source-coverage.f64.npy', coverage)
        np.save(folder/'route.u8.npy', route)
        values = np.empty((len(positions), len(BUDGETS)), np.float64)
        for j, budget in enumerate(BUDGETS):
            level = recipe['policy'][str(budget)]
            if level == 'exclusive_fine':
                assert budget in [15, 250]
                values[:, j] = fine[:, [15, 250].index(budget)]
            else:
                values[:, j] = scores[(case, level)][:, j]
        if w.mode == 'development_canary':
            np.testing.assert_array_equal(fine, w.array(recipe['development_fine_scores'])[positions])
    else:
        raise ValueError(recipe['kind'])
    if w.mode == 'development_canary':
        start = recipe['development_query_slice'][0]
        np.testing.assert_array_equal(newpoints, oldpoints[start+positions])
    assert values.shape == (len(positions), 4) and np.isfinite(values).all()
    assert np.all((values >= -1e-13) & (values <= 1+1e-13))
    np.save(folder/'query-coordinates.f32.npy', newpoints)
    np.save(folder/'recall.f64.npy', values)
    transition = np.diff(values, axis=1)
    np.save(folder/'transition-delta.f64.npy', transition)
    result = {'status': 'complete', 'utc': now(), 'mode': w.mode, 'recipe_key': key(recipe),
        'name': name, 'dimension': d, 'label': label, 'queries': len(positions), 'references': len(reference),
        'budgets': BUDGETS, 'kind': recipe['kind'], 'placement_checks': placement,
        'scoring_checks': scoring, 'placement_seconds': placement_seconds, 'score_seconds': score_seconds,
        'source_receipt_sha256': w.bind(root/'complete.json'),
        'reference_coordinate_descriptor': recipe['reference_and_development_coordinates'],
        'seconds': time.monotonic()-tick,
        'development_coordinate_and_score_replay_bit_exact': w.mode == 'development_canary',
        'transitions': [{'from_budget': a, 'to_budget': b,
                         'gain_fraction': float(np.mean(transition[:, j] > 1e-13)),
                         'loss_fraction': float(np.mean(transition[:, j] < -1e-13)),
                         'delta_mean': float(transition[:, j].mean()),
                         'delta_quantiles': np.quantile(transition[:, j], [0, .05, .5, .95, 1]).tolist()}
                        for j, (a, b) in enumerate(zip(BUDGETS[:-1], BUDGETS[1:]))],
        'files': {p.name: sha(p) for p in folder.glob('*.npy')},
        'cost_scope': 'Query-only placement/scoring overhead. Reused fitting, graph, reference projection and payload costs remain in frozen cost basis; they are not zero.'}
    if recipe.get('composition'):
        result['composition_code_sha256'] = placement[0]['composition_code_sha256']
        result['composition_dependency_placement_seconds'] = placement[0]['reused_dependency_placement_seconds']
        result['cost_scope'] += ' Composite placement_seconds is only composition overhead; both dependency placements remain separately recorded and required.'
    write(folder/'complete.json', result)
    scores[(case, label)] = values
    return {'recipe_key': key(recipe), 'receipt_sha256': sha(folder/'complete.json'),
            'seconds': result['seconds']}


def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT'])
    w = Workflow(intent_name); write(out/'intent.json', w.intent)
    source = H/w.intent['source_stage']
    upstream(w, source, allow_source_reuse=True)
    numba.set_num_threads(2)
    records, scores = [], {}
    # Parent policy coordinates must be available before composing fine levels.
    ordered = ordered_recipes(w.recipes)
    with threadpool_limits(limits=2):
        for recipe in ordered:
            guard(); records.append(one(w, recipe, source, out, scores))
            write(out/'progress.json', {'status': 'query_placement_and_scoring', 'utc': now(),
                'complete': len(records), 'total': len(ordered)})
            print({'completed': key(recipe), 'seconds': records[-1]['seconds']}, flush=True)
    write(out/'bindings.json', w.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'mode': w.mode,
        'seconds': time.monotonic()-tick, 'recipes': records, 'intent_sha256': w.intent_sha,
        'source_summary_sha256': w.bind(source/'summary.json'), 'bindings_sha256': sha(out/'bindings.json'),
        'fresh_quality_opened': w.mode == 'fresh',
        'scope': 'Fresh unique query families conditional on fixed training maps and reference roles. Development replay makes no new quality inference.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--intent-name', required=True)
    run(parser.parse_args().intent_name)
