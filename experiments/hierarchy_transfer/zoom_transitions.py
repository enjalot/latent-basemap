"""Global interpolation stress test with frozen training-only frame alignment."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha
from assembly_math import transform, qualify_transform, blend, qualify_blend, fixture
from local_assembly import bound
from layout import similarity
from score_math import map_recall, audit, BUDGETS
from followup_stats import analyze


def distribution(values):
    return {'n': len(values), 'mean': float(values.mean()),
            'RMS': float(np.sqrt(np.mean(values**2))),
            'quantiles_p0_p10_p50_p90_p95_p99_p100': np.quantile(values, [0, .1, .5, .9, .95, .99, 1]).tolist()}


def movement_groups(name, key, values):
    root = H/'cohorts-v1'/name
    r = read(root/'complete.json')
    assert sha(root/'labels.json') == r['files']['labels.json']
    assert r['role_receipt_sha256'] == sha(H/'evaluation-panels-v1'/name/'complete.json')
    labels = read(root/'labels.json')
    boundary = bound(H/'static-evaluation-v2'/key, 'query-boundary.bool.npy')
    labels['boundary'] = np.where(boundary, 'boundary', 'interior').tolist()
    result = {}
    for axis, items in labels.items():
        items = np.asarray(items)
        assert len(items) == len(values)
        result[axis] = {str(group): {**distribution(values[items == group]), 'eligible': bool((items == group).sum() >= 40)}
                        for group in np.unique(items)}
    return result


def one(name, d, out):
    with threadpool_limits(limits=2):
        return inner(name, d, Path(out))


def inner(name, d, out):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    source = H/'source-search-v1'/name
    sr = read(source/'complete.json')
    ip, ids, mass = [bound(source, x, sr) for x in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    assembly, static, large = (H/s/key for s in ['local-assembly-v1', 'static-evaluation-v2', 'large-evaluation-v1'])
    ar, br, lr = (read(p/'complete.json') for p in [assembly, static, large])
    assert ar['source_receipt_sha256'] == br['source_search_receipt_sha256'] == sha(source/'complete.json')
    large_source = H/'large-source-search-v1'/name
    lsr = read(large_source/'complete.json')
    assert lr['source_receipt_sha256'] == sha(large_source/'complete.json')
    for filename in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']:
        assert sha(large_source/filename) == lsr['files'][filename] == sr['files'][filename]
    fine, medium, coarse = [bound(p, f'{label}-projected.f32.npy', receipt) for p, label, receipt in
                            [(assembly, 'local_stitch', ar), (static, 'parent100', br), (large, 'coarse200', lr)]]
    fine_score, medium_score, coarse_score = [bound(p, f'{label}-recall.f64.npy', receipt) for p, label, receipt in
                                              [(assembly, 'local_stitch', ar), (static, 'parent100', br), (large, 'coarse200', lr)]]
    parent_fit, coarse_fit = H/'parent-maps-v2'/key, H/'large-maps-v1'/key
    parent_train = bound(parent_fit, 'parent100.f32.npy')
    coarse_train = bound(coarse_fit, 'coarse200.f32.npy')
    parameters = lr['transition']['transform']
    replay, fitted = similarity(parent_train, coarse_train[:65536])
    np.testing.assert_allclose(transform(parent_train, parameters), replay, rtol=0, atol=3e-12)
    np.testing.assert_allclose(fitted['rotation'], parameters['rotation'], rtol=0, atol=2e-12)
    transformed64 = transform(medium, parameters)
    transformed = transformed64.astype(np.float32)
    qualification = qualify_transform(medium, parameters)
    medium_radius = float(np.sqrt(np.mean(np.sum((parent_train.astype(float)-parent_train.mean(0, dtype=float))**2, axis=1))))
    coarse_radius = float(np.sqrt(np.mean(np.sum((coarse_train.astype(float)-coarse_train.mean(0, dtype=float))**2, axis=1))))
    assert medium_radius > 0 and coarse_radius > 0
    assert abs(coarse_radius-lr['transition']['coarse_RMS_radius']) < 1e-12
    transformed_score, transformed_ties = map_recall(transformed[:262144], transformed[262144:], ip, ids, mass, workers=2)
    transformed_witness = audit(transformed[:262144], transformed[262144:], ip, ids, mass, transformed_score)
    # A similarity preserves exact ranks. FP32 rounding can change close distance ties.
    rounding_diagnostic = {'endpoint_rescored_after_cast': True,
                           'changed_query_fraction_by_budget': np.mean(abs(transformed_score-medium_score) > 1e-13, axis=0).tolist(),
                           'mean_recall_delta_by_budget': (transformed_score-medium_score).mean(0).tolist(),
                           'max_point_rounding_norm': float(np.linalg.norm(transformed.astype(float)-transformed64, axis=1).max()),
                           'ties': transformed_ties, 'full_distance_witnesses': transformed_witness}
    np.save(folder/'medium-in-coarse-frame.f32.npy', transformed)
    pairs = [('fine_global_to_medium', fine, medium, fine_score, medium_score, medium_radius),
             ('medium_to_coarse', transformed, coarse, transformed_score, coarse_score, coarse_radius)]
    records, delta, columns = {}, [], []
    for label, left, right, left_score, right_score, radius in pairs:
        movement = np.linalg.norm(right.astype(float)-left.astype(float), axis=1)/radius
        lower = np.minimum(left_score, right_score)
        np.save(folder/f'{label}-movement.f64.npy', movement)
        np.save(folder/f'{label}-endpoint-min-recall.f64.npy', lower)
        samples = []
        for alpha in [0, .25, .5, .75, 1.]:
            guard()
            start = time.monotonic()
            points = blend(left, right, alpha)
            math_witness = qualify_blend(left, right, alpha)
            if alpha == 0:
                np.testing.assert_array_equal(points, left)
                values, ties = left_score, {'reused_hash_bound_endpoint': True}
            elif alpha == 1:
                np.testing.assert_array_equal(points, right)
                values, ties = right_score, {'reused_hash_bound_endpoint': True}
            else:
                values, ties = map_recall(points[:262144], points[262144:], ip, ids, mass, workers=2)
                delta.append(values-lower)
                columns.extend({'pair': label, 'alpha': alpha, 'control': 'per_query_endpoint_minimum', 'budget': b} for b in BUDGETS)
            witness = audit(points[:262144], points[262144:], ip, ids, mass, values)
            np.save(folder/f'{label}-alpha{alpha:g}-recall.f64.npy', values)
            samples.append({'alpha': alpha, 'means': values.mean(0).tolist(),
                            'fraction_below_both_endpoints': np.mean(values < lower-1e-13, axis=0).tolist(),
                            'mean_delta_from_per_query_endpoint_minimum': (values-lower).mean(0).tolist(),
                            'mean_negative_part': np.minimum(values-lower, 0).mean(0).tolist(),
                            'ties': ties, 'full_distance_witnesses': witness, 'blend_witness': math_witness,
                            'seconds': time.monotonic()-start})
            write(folder/'progress.json', {'status': 'transition_scoring', 'utc': now(), 'pair': label, 'alpha': alpha})
        records[label] = {'training_RMS_radius': radius, 'references_movement': distribution(movement[:262144]),
                          'queries_movement': distribution(movement[262144:]),
                          'query_cohort_movement': movement_groups(name, key, movement[262144:]), 'alphas': samples}
    differences = np.concatenate(delta, axis=1)
    assert differences.shape == (2048, 24)
    inference = analyze(name, key, differences, columns, 202610182041, folder)
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'budgets': BUDGETS,
              'pairs': records, 'inference': inference, 'alignment_qualification': qualification,
              'alignment_rounding': rounding_diagnostic, 'training_alignment': parameters,
              'source_receipt_sha256': sha(source/'complete.json'),
              'input_receipts': {str(p/'complete.json'): sha(p/'complete.json') for p in [assembly, static, large, parent_fit, coarse_fit]},
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
              'scope': 'Global coordinate interpolation diagnostic. Endpoint-minimum is an oracle diagnostic, not a deployable policy. No camera, filtered-view, all-alpha or perceptual-continuity guarantee.'}
    write(folder/'complete.json', result)
    return {'name': name, 'dimension': d, 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'zoom-transition-intent-v1.json')
    write(out/'intent.json', intent)
    write(out/'math-qualification.json', fixture())
    records = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n in intent['panels'] for d in intent['dimensions']]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'zoom_transition_stress_test', 'utc': now(), 'complete': len(records), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
