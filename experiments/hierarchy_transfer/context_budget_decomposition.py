"""Fixed budget curve and gained/displaced truth accounting for added context."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from context_budget_math import decomposition, witness, fixture
from score_math import map_recall, audit
from followup_stats import analyze


def bound(root, name, receipt=None):
    receipt = read(root/'complete.json') if receipt is None else receipt
    assert sha(root/name) == receipt['files'][name]
    return np.load(root/name)


def local_truth(refids, queryids, truth, nref=262144):
    assert len(refids) == len(np.unique(refids))
    inverse = np.full(nref, -1, np.int32)
    inverse[refids] = np.arange(len(refids), dtype=np.int32)
    ptr, indices, weights = [0], [], []
    ip, ids, mass = truth
    for q in queryids:
        lo, hi = ip[q:q+2]
        selected = inverse[ids[lo:hi]]
        keep = selected >= 0
        indices.extend(selected[keep].tolist())
        weights.extend(mass[lo:hi][keep].tolist())
        ptr.append(len(indices))
    return np.asarray(ptr, np.int64), np.asarray(indices, np.int32), np.asarray(weights, np.float64)


def one(name, d, out):
    with threadpool_limits(limits=2):
        return inner(name, d, Path(out))


def inner(name, d, out):
    tick = time.monotonic()
    intent = read(H/'context-budget-decomposition-intent-v1.json')
    budgets = intent['budgets']
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    source, context, zoom, routing, static = (H/stage/key for stage in
        ['context-source-v1', 'context-evaluation-v1', 'zoom-evaluation-v1', 'zoom-neighbors-v1', 'static-evaluation-v2'])
    sr, cr, zr, rr, br = [read(p/'complete.json') for p in [source, context, zoom, routing, static]]
    assert cr['source_receipt_sha256'] == sha(source/'complete.json')
    assert cr['old_zoom_receipt_sha256'] == sha(zoom/'complete.json')
    assert cr['static_receipt_sha256'] == sha(static/'complete.json')
    assert sr['original_neighbor_receipt_sha256'] == sha(routing/'complete.json')
    assert sha(routing/'route.u8.npy') == rr['route_sha256']
    route = np.load(routing/'route.u8.npy')
    views = bound(zoom, 'per-view-raw.f32.npy', zr)
    target, random = [bound(source, f'{label}-route.i16.npy', sr) for label in ['target', 'random']]
    extras = {'target': target, 'random': random}
    truthroot = H/'source-search-v1'/name
    assert sr['source_receipt_sha256'] == zr['source_search_receipt_sha256'] == sha(truthroot/'complete.json')
    truth = tuple(bound(truthroot, filename) for filename in
                  ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy'])
    scores = {label: np.empty((2048, len(budgets))) for label in ['exclusive', 'target', 'random']}
    gained = {label: np.empty((2048, len(budgets))) for label in extras}
    displaced = {label: np.empty((2048, len(budgets))) for label in extras}
    extra_share = {label: np.empty((2048, len(budgets))) for label in extras}
    seen = np.zeros(2048, np.uint8)
    checks = []
    max_identity_error = 0.
    for w in range(16):
        guard()
        primary = np.flatnonzero(route[:262144] == w)
        queryids = np.flatnonzero(route[262144:] == w)
        if not len(queryids):
            checks.append({'window': w, 'queries': 0})
            continue
        assert len(primary) >= max(budgets)
        q = views[262144+queryids]
        local = local_truth(primary, queryids, truth)
        exclusive, diagnostic = map_recall(views[primary], q, *local, budgets=budgets, workers=2)
        scores['exclusive'][queryids] = exclusive
        check = {'window': w, 'queries': len(queryids), 'primary_references': len(primary),
                 'exclusive_ties': diagnostic,
                 'exclusive_witnesses': audit(views[primary], q, *local, exclusive, count=min(8, len(q)), budgets=budgets),
                 'arms': {}}
        part = source/f'w{w:02d}'
        positions = bound(part, 'extra-positions.i32.npy')
        extra_points = bound(context, f'w{w:02d}-extra-union.f32.npy', cr)
        assert len(positions) == len(extra_points)
        assert len(np.intersect1d(positions, primary)) == 0
        for label, assignment in extras.items():
            mask = assignment[positions] == w
            refs = np.r_[primary, positions[mask]]
            points = np.concatenate([views[primary], extra_points[mask]])
            np.testing.assert_array_equal(points[:len(primary)], views[primary])
            local = local_truth(refs, queryids, truth)
            value, retained, gain, share, diagnostic = decomposition(points, q, *local, len(primary), budgets)
            loss = exclusive-retained
            assert loss.min() >= -2e-13
            error = float(abs(value-exclusive-(gain-loss)).max())
            assert error <= 2e-13
            max_identity_error = max(max_identity_error, error)
            scores[label][queryids], gained[label][queryids] = value, gain
            displaced[label][queryids], extra_share[label][queryids] = loss, share
            check['arms'][label] = {'references': len(refs), 'ties': diagnostic,
                'decomposition_witnesses': witness(points, q, *local, len(primary), budgets,
                                                   [value, retained, gain, share]),
                'max_identity_error': error, 'minimum_primary_displacement': float(loss.min())}
        checks.append(check)
        seen[queryids] += 1
        write(folder/'progress.json', {'status': 'context_budget_decomposition', 'utc': now(), 'windows': w+1, 'total': 16})
    assert np.all(seen == 1)
    for label in scores:
        oldlabel = 'exclusive_replay' if label == 'exclusive' else label
        old = bound(context, f'{oldlabel}-fine-recall.f64.npy', cr)
        np.testing.assert_array_equal(scores[label][:, [budgets.index(15), budgets.index(250)]], old)
    controls = {}
    for label in ['parent100', 'whole250']:
        coordinates = bound(static, f'{label}-projected.f32.npy', br)
        value, diagnostics = map_recall(coordinates[:262144], coordinates[262144:], *truth, budgets=budgets, workers=2)
        control_check = audit(coordinates[:262144], coordinates[262144:], *truth, value, budgets=budgets)
        original = bound(static, f'{label}-recall.f64.npy', br)
        np.testing.assert_array_equal(value[:, [budgets.index(b) for b in [15, 250, 2000]]], original[:, :3])
        scores[label] = value
        controls[label] = {'ties': diagnostics, 'full_distance_witnesses': control_check,
                           'coordinate_sha256': sha(static/f'{label}-projected.f32.npy'),
                           'old_three_budgets_bitexact': True}
    columns, deltas = [], []
    for candidate, control in intent['contrasts']:
        deltas.append(scores[candidate]-scores[control])
        columns.extend({'candidate': candidate, 'control': control, 'budget': b} for b in budgets)
    delta = np.concatenate(deltas, axis=1)
    assert delta.shape == (2048, 48)
    inference = analyze(name, key, delta, columns, intent['inference']['seed'], folder)
    for label, value in scores.items():
        np.save(folder/f'{label}-recall.f64.npy', value)
    for label in extras:
        for field, values in [('gained', gained), ('displaced', displaced), ('extra-budget-share', extra_share)]:
            np.save(folder/f'{label}-{field}.f64.npy', values[label])
    cohortroot = H/'cohorts-v1'/name
    receipt = read(cohortroot/'complete.json')
    assert sha(cohortroot/'labels.json') == receipt['files']['labels.json']
    labels = read(cohortroot/'labels.json')
    labels['boundary'] = np.where(np.load(static/'query-boundary.bool.npy'), 'boundary', 'interior').tolist()
    descriptive = {}
    for axis, values in labels.items():
        values = np.asarray(values)
        descriptive[axis] = {}
        for group in np.unique(values):
            mask = values == group
            descriptive[axis][str(group)] = {'queries': int(mask.sum()), 'eligible': bool(mask.sum() >= 40),
                'arms': {label: {'gained': gained[label][mask].mean(0).tolist(),
                                 'displaced': displaced[label][mask].mean(0).tolist(),
                                 'extra_budget_share': extra_share[label][mask].mean(0).tolist()} for label in extras}}
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'budgets': budgets,
              'means': {k: v.mean(0).tolist() for k, v in scores.items()},
              'decomposition': {label: {'gained': gained[label].mean(0).tolist(),
                                        'displaced': displaced[label].mean(0).tolist(),
                                        'extra_budget_share': extra_share[label].mean(0).tolist()} for label in extras},
              'max_decomposition_identity_error': max_identity_error, 'inference': inference,
              'decomposition_cohorts_descriptive': descriptive, 'windows': checks, 'global_controls': controls,
              'all_old_fine_B15_B250_bitexact': True, 'original_query_and_primary_reference_coordinates_unchanged': True,
              'bindings': {str(p/'complete.json'): sha(p/'complete.json') for p in [source, context, zoom, routing, static, truthroot]},
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
              'scope': intent['inference']['scope']}
    write(folder/'complete.json', result)
    return {'name': name, 'dimension': d, 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'context-budget-decomposition-intent-v1.json')
    write(out/'intent.json', intent)
    write(out/'math-qualification.json', fixture())
    records = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n in intent['panels'] for d in intent['dimensions']]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'context_budget_cases', 'utc': now(), 'complete': len(records), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
