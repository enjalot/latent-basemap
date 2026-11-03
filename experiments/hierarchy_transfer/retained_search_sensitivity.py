"""Characterize rebuilt-search numerical drift on fixed old query inputs.

This does not rank recipes, tune search or create a new confirmation set.
The recorded-input replay remains a separate, exact implementation check.
"""
import argparse
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, C, PRIOR, guard, read, write, sha, now
from fresh_incumbent_math import Strong
from incumbent_helpers import conditional_math, validate_dependencies, legacy
from score_math import map_recall, audit
from report_metric import export

def setup():
    intent_path = H/'retained-search-sensitivity-intent-v1.json'
    intent = read(intent_path); s = Strong(intent['original_intent_name'])
    assert s.mode == 'development_canary' and len(s.positions) == 16
    s.w.bind(intent_path)
    for p, digest in intent['evidence'].items(): s.w.bind(p, digest)
    return s, intent

def stage(s, name):
    root = H/name; terminal = read(root/'terminal.json')
    assert terminal['status'] == 'complete'
    s.w.bind(root/'summary.json', terminal['summary_sha256']); r = read(root/'summary.json')
    assert r['sensitivity_intent_sha256'] == sha(H/'retained-search-sensitivity-intent-v1.json')
    s.w.bind(root/'bindings.json', r['bindings_sha256'])
    for p, digest in read(root/'bindings.json').items(): s.w.bind(p, digest)
    for f, digest in r['files'].items(): s.w.bind(root/f, digest)
    return root, r

def differences(a, b):
    delta = a.astype(np.float64)-b.astype(np.float64)
    distances = np.linalg.norm(delta, axis=1)
    return {'rows': len(a), 'exact_row_fraction': float(np.mean(np.all(a == b, axis=1))),
        'max_coordinate_abs_difference': float(np.max(abs(delta))),
        'displacement_quantiles': np.quantile(distances, [0, .5, .9, 1]).tolist()}

def conditional(s, intent, out):
    native, _ = s.upstream('native'); source, sr = s.upstream('source'); old, _ = s.upstream('conditional')
    assert sr['source_rebuild_qualified']
    nn = s.old_array(source/'production/global', 'nearest.u32.npy')
    cosine = s.old_array(source/'production/global', 'cosine.f32.npy')
    oldnn = np.load(C/'support4m-graph-v1/placement-search/nearest.u32.npy', mmap_mode='r')[:32]
    oldcos = np.load(C/'support4m-graph-v1/placement-search/cosine.f32.npy', mmap_mode='r')[:32]
    evaluation = validate_dependencies(); records = []
    for d in [2, 3]:
        guard(); helper = conditional_math(d, evaluation)
        direct = s.old_array(native, f'native-{d}d.f32.npy', True)
        oldnative = s.old_array(native, f'old32-native-{d}d.f32.npy', True)
        affine, selected, receipt = helper.place(np.concatenate([oldnative, direct]),
            np.concatenate([oldnn, nn]), np.concatenate([oldcos, cosine]))
        checks = {}
        for label, points in [('affine4M', affine), ('selected', selected)]:
            np.testing.assert_array_equal(points[:32], np.load(evaluation.controls(d)[label][0], mmap_mode='r')[:32])
            assert np.isfinite(points).all()
            previous = s.old_array(old, f'{label}-{d}d.f32.npy', True)
            checks[label] = differences(points[32:], previous)
            np.save(out/f'{label}-{d}d.f32.npy', points[32:])
        records.append({'dimension': d, 'original32_bitexact': True, 'rules': receipt, 'recorded_input_differences': checks})
    return {'conditional_differences': records, 'source_rebuild_qualified': True}

def local(s, intent, out):
    import numba
    numba.set_num_threads(1)
    native, _ = s.upstream('native'); source, _ = s.upstream('source'); original, _ = s.upstream('local')
    conditional_root, _ = stage(s, intent['conditional_stage'])
    helper = legacy('openalex_confirmation_local'); helper.check = guard
    for f, digest in read(helper.VENDOR/'manifest.json').items(): s.w.bind(helper.VENDOR/f, digest)
    base = s.old_array(native, 'native-2d.f32.npy', True)
    route = s.old_array(source, 'geometry-route.i16.npy', True)
    result = np.empty_like(base); seen = np.zeros(len(base), np.uint8); checks = []
    for window in np.unique(route):
        guard(); key = f'2d-w{window:03d}'; search = source/'production'/key
        sr = s.w.receipt(search); assert sr['gate_passed']
        positions = s.old_array(search, 'query-rows.u32.npy')
        np.testing.assert_array_equal(positions, np.flatnonzero(route == window))
        fit = PRIOR/'openalex-4m-full-fit-v1'/key; fr = s.w.receipt(fit)
        assert fr['graph_receipt_sha256'] == sr['graph_receipt_sha256']
        raw = np.array(s.old_array(fit, 'local.f32.npy'), copy=True)
        np.testing.assert_array_equal(helper.aligned(raw, fr['alignment']), s.old_array(fit, 'aligned.f64.npy'))
        nn, cos = s.old_array(search, 'nearest-local.i32.npy'), s.old_array(search, 'cosine.f64.npy')
        placed, receipt = helper.insert(raw, nn, cos, mode='standard', check=guard)
        assert receipt['fixed_reference_unchanged']
        for edge in [0, len(positions)-1]:
            single = helper.wrapper_single(raw, nn[edge:edge+1], cos[edge:edge+1])
            np.testing.assert_array_equal(single[0], placed[edge])
        proposed = helper.aligned(placed, fr['alignment']).astype(np.float32)
        capped, _ = helper.totalcap(base[positions], proposed)
        np.testing.assert_allclose(helper.scalar_cap(base[positions], proposed), capped, atol=2e-6, rtol=1e-7)
        result[positions] = capped; seen[positions] += 1
        checks.append({'window': int(window), 'queries': len(positions), 'public_actual_input_bitexact': True})
    np.testing.assert_array_equal(seen, np.ones_like(seen))
    cond = s.old_array(conditional_root, 'selected-2d.f32.npy', True)
    mixture = helper.mix(cond, result, base)
    proposed = (.15*cond.astype(np.float64)+.85*result.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(helper.scalar_cap(base, proposed), mixture, atol=2e-6, rtol=1e-7)
    assert np.isfinite(mixture).all() and np.linalg.norm(mixture.astype(np.float64)-base, axis=1).max() <= 5
    np.save(out/'local-2d.f32.npy', result); np.save(out/'selected085-2d.f32.npy', mixture)
    return {'checks': checks, 'local_differences': differences(result, s.old_array(original, 'local-2d.f32.npy', True)),
        'mixture_differences': differences(mixture, s.old_array(original, 'selected085-2d.f32.npy', True))}

def report(s, intent, out):
    native, _ = s.upstream('native'); recorded_evaluation, _ = s.upstream('evaluation')
    qualification, qr = s.upstream('report') if 'report_stage' in s.intent else (H/'fresh-incumbent-report-canary-v1', None)
    terminal = read(qualification/'terminal.json'); assert terminal['status'] == 'complete'
    s.w.bind(qualification/'summary.json', terminal['summary_sha256'])
    qs = read(qualification/'summary.json'); s.w.bind(qualification/'canary-qualification.json', qs['canary_qualification_sha256'])
    assert read(qualification/'canary-qualification.json')['status'] == 'passed'
    cond, cr = stage(s, intent['conditional_stage']); loc, lr = stage(s, intent['local_stage'])
    truth = [s.old_array(native, f, True) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    rows, checks = [], []
    for d in [2, 3]:
        path = Path(s.catalog['controls'][str(d)]); references = s.old_array(path.parent, path.name, True)[:s.nref]
        current = s.old_array(loc if d == 2 else cond, 'selected085-2d.f32.npy' if d == 2 else 'selected-3d.f32.npy', True)
        values, ties = map_recall(references, current, *truth, workers=2)
        witness = audit(references, current, *truth, values, count=16)
        previous = s.old_array(recorded_evaluation/f'openalex-{d}d/retained_incumbent', 'recall.f64.npy')
        delta = values-previous
        np.save(out/f'rebuilt-recall-{d}d.f64.npy', values); np.save(out/f'delta-{d}d.f64.npy', delta)
        for j, budget in enumerate([15, 250, 2000, 16000]):
            for q in range(16): rows.append({'dimension': d, 'budget': budget, 'old_query_position': int(s.positions[q]),
                'recorded_recall': float(previous[q, j]), 'rebuilt_recall': float(values[q, j]), 'difference': float(delta[q, j])})
        checks.append({'dimension': d, 'ties': ties, 'full_distance_witnesses': witness,
            'exact_score_fraction_by_budget': np.mean(values == previous, axis=0).tolist(),
            'max_abs_recall_difference_by_budget': np.max(abs(delta), axis=0).tolist(),
            'mean_recall_difference_by_budget': delta.mean(0).tolist()})
    export(out/'all-query-score-differences.csv', rows)
    return {'score_differences': checks, 'conditional_differences': cr['conditional_differences'],
        'local_differences': lr['local_differences'], 'mixture_differences': lr['mixture_differences'],
        'CSV_sha256': sha(out/'all-query-score-differences.csv'), 'recorded_input_replay_passed': True,
        'source_rebuild_qualified': True, 'no_significance_test_or_new_recipe_selection': True}

def run(mode):
    tick = time.monotonic(); s, intent = setup(); out = Path(os.environ['TRANSFER_OUT'])
    result = {'conditional': conditional, 'local': local, 'report': report}[mode](s, intent, out)
    s.finish(out, **result, seconds=time.monotonic()-tick, sensitivity_intent_sha256=sha(H/'retained-search-sensitivity-intent-v1.json'),
        mode='development_canary', input_kind='qualified_rebuilt_search_canary',
        scope='16 fixed old queries. All measured coordinate/score differences retained. No new search, fitting, recipe tuning, inferential claim or fresh-role access.')

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['conditional', 'local', 'report'], required=True)
    with threadpool_limits(limits=2): run(p.parse_args().mode)
