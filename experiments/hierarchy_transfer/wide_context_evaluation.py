"""Context-budget transfer with fixed placements and a separate fixed-truth diagnostic."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from projection import project
from scaled_math import placement_check, timing_gate
from wide_evaluation import qualify_placement
from wide_context_math import bound, local_truth, sparse_scores, coverage, overlap, fixture, artifact_bytes, OLD, NREF, NQ
from context_budget_math import decomposition, witness
from followup_stats import analyze


def one(name, d, out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, d, Path(out))


def inner(name, d, out):
    tick = time.monotonic()
    intent = read(H/'wide-context-budget-intent-v1.json')
    budgets = intent['budgets']
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    source, wide, old_context, old_source, old_budget = (H/stage/key for stage in
        ['wide-context-source-v1', 'wide-evaluation-v2', 'context-evaluation-v1', 'context-source-v1', 'context-budget-decomposition-v1'])
    sr, wr, cr, osr, obr = [read(p/'complete.json') for p in [source, wide, old_context, old_source, old_budget]]
    global_source = H/'wide-source-v2'/name
    original_source = H/'source-search-v1'/name
    parent = H/'parent-maps-v2'/key
    assert sr['parent_receipt_sha256'] == sha(parent/'complete.json')
    local_fit_receipt = read(H/'local-maps-v2'/key/'complete.json')
    assert sr['source_receipt_sha256'] == wr['source_receipt_sha256'] == sha(global_source/'complete.json')
    assert sr['old_context_source_receipt_sha256'] == cr['source_receipt_sha256'] == sha(old_source/'complete.json')
    assert osr['source_receipt_sha256'] == sha(original_source/'complete.json')
    assert obr['bindings'][str(old_context/'complete.json')] == sha(old_context/'complete.json')
    route = bound(source, 'route.u8.npy', sr)
    target = bound(source, 'target-route.i16.npy', sr)
    random = bound(source, 'random-route.i16.npy', sr)
    assignments = {'target': target, 'random': random}
    assert np.array_equal(target >= 0, random >= 0)
    for label, values in assignments.items():
        np.testing.assert_array_equal(values[:OLD], bound(old_source, f'{label}-route.i16.npy', osr))
    views = bound(wide, 'fine-per-view-raw.f32.npy', wr)
    original_views = bound(H/'zoom-evaluation-v1'/key, 'per-view-raw.f32.npy')
    assert views.shape == (NREF+NQ, d)
    np.testing.assert_array_equal(views[:OLD], original_views[:OLD])
    np.testing.assert_array_equal(views[NREF:], original_views[OLD:])
    truth_files = ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']
    truths = {label: tuple(bound(root, f) for f in truth_files) for label, root in
              [('current', global_source), ('original', original_source)]}
    shared_truth = overlap(truths['original'], truths['current'])
    np.save(folder/'source-truth-overlap.f64.npy', shared_truth)
    old_prefix_mass = bound(global_source, 'source15-old-prefix-mass.f64.npy')
    scores = {task: {label: np.empty((NQ, len(budgets))) for label in ['exclusive', 'target', 'random']}
              for task in truths}
    covers = {task: {label: np.empty(NQ) for label in ['exclusive', 'target', 'random']} for task in truths}
    accounting = {task: {label: {field: np.empty((NQ, len(budgets))) for field in
                   ['gained', 'displaced', 'extra_budget_share']} for label in assignments} for task in truths}
    old_scores = {label: bound(old_budget, f'{label}-recall.f64.npy', obr) for label in ['exclusive', 'target', 'random']}
    old_budgets = obr['budgets']
    seen = np.zeros(NQ, np.uint8)
    windows, placement_seconds, max_identity = [], 0., 0.
    for w in range(16):
        guard()
        newpart, oldpart = source/f'w{w:02d}', old_source/f'w{w:02d}'
        nr, oldpr = read(newpart/'complete.json'), read(oldpart/'complete.json')
        assert nr == sr['windows'][w]
        assert nr['old_context_window_receipt_sha256'] == sha(oldpart/'complete.json')
        graph = H/'local-graphs-v2'/key/f'w{w:02d}'
        assert local_fit_receipt['fits'][w]['graph_receipt_sha256'] == sha(graph/'complete.json')
        assert read(graph/'complete.json')['window_ids_sha256'] == nr['window_ids_sha256'] == oldpr['training_window_ids_sha256']
        assert nr['window_ids_sha256'] == sha(parent/f'window{w:02d}-ids.i32.npy')
        newpos = bound(newpart, 'new-extra-positions.i32.npy', nr)
        oldpos = bound(oldpart, 'extra-positions.i32.npy', oldpr)
        np.testing.assert_array_equal(newpos, np.flatnonzero((target[OLD:] == w) | (random[OLD:] == w))+OLD)
        np.testing.assert_array_equal(oldpos, np.flatnonzero((target[:OLD] == w) | (random[:OLD] == w)))
        nn, cosine = bound(newpart, 'nearest.i32.npy', nr), bound(newpart, 'cosine.f64.npy', nr)
        oldnn, oldcos = bound(oldpart, 'nearest.i32.npy', oldpr, mmap=True), bound(oldpart, 'cosine.f64.npy', oldpr, mmap=True)
        oldpoints = bound(old_context, f'w{w:02d}-extra-union.f32.npy', cr)
        fixed = bound(H/'local-maps-v2'/key, f'w{w:02d}-raw.f32.npy')
        chosen, expected, placement_witness = placement_check(fixed, nn, cosine)
        nold, nnew = min(4, len(oldnn)), min(4, len(nn))
        if nold+nnew:
            mixed = qualify_placement(fixed, np.concatenate([oldnn[:nold], nn[:nnew]]),
                                       np.concatenate([oldcos[:nold], cosine[:nnew]]), oldpoints[:nold], nold)
        else:
            mixed = {'no_old_or_new_extra_references': True}
        start = time.monotonic()
        newpoints = project(fixed, nn, cosine, batch=256, parallel=True) if len(nn) else np.empty((0, d), np.float32)
        placement_seconds += time.monotonic()-start
        np.testing.assert_array_equal(newpoints[chosen], expected)
        np.save(folder/f'w{w:02d}-new-extra-union.f32.npy', newpoints)
        primary = np.flatnonzero(route[:NREF] == w)
        qids = np.flatnonzero(route[NREF:] == w)
        assert not np.intersect1d(primary, np.r_[oldpos, newpos]).size
        row = {'window': w, 'primary_references': len(primary), 'queries': len(qids),
               'old_extra_union': len(oldpos), 'new_extra_union': len(newpos),
               'placement_witness': placement_witness, 'mixed_old_new_parity': mixed,
               'production_matches_new_input_witnesses': True,
               'source_window_receipt_sha256': sha(newpart/'complete.json'),
               'local_fit_sha256': sha(H/'local-maps-v2'/key/f'w{w:02d}-raw.f32.npy'), 'tasks': {}}
        if len(qids):
            queries = views[NREF+qids]
            prefix_primary = primary[primary < OLD]
            replay, _ = sparse_scores(views[prefix_primary], queries,
                local_truth(prefix_primary, qids, truths['original'], nref=NREF), old_budgets)
            np.testing.assert_array_equal(replay, old_scores['exclusive'][qids])
            for task, truth in truths.items():
                local = local_truth(primary, qids, truth, nref=NREF)
                baseline, check = sparse_scores(views[primary], queries, local, budgets)
                scores[task]['exclusive'][qids] = baseline
                covers[task]['exclusive'][qids] = coverage(local)
                row['tasks'][task] = {'exclusive': check}
            for label, assignment in assignments.items():
                oldmask, newmask = assignment[oldpos] == w, assignment[newpos] == w
                refs = np.r_[primary, oldpos[oldmask], newpos[newmask]]
                points = np.concatenate([views[primary], oldpoints[oldmask], newpoints[newmask]])
                prefix_refs = np.r_[prefix_primary, oldpos[oldmask]]
                prefix_points = np.concatenate([views[prefix_primary], oldpoints[oldmask]])
                replay, _ = sparse_scores(prefix_points, queries,
                    local_truth(prefix_refs, qids, truths['original'], nref=NREF), old_budgets)
                np.testing.assert_array_equal(replay, old_scores[label][qids])
                for task, truth in truths.items():
                    local = local_truth(refs, qids, truth, nref=NREF)
                    value, retained, gain, share, diagnostic = decomposition(points, queries, *local, len(primary), budgets)
                    loss = scores[task]['exclusive'][qids]-retained
                    assert loss.min() >= -2e-13
                    error = float(abs(value-scores[task]['exclusive'][qids]-(gain-loss)).max())
                    assert error <= 2e-13
                    max_identity = max(max_identity, error)
                    scores[task][label][qids] = value
                    covers[task][label][qids] = coverage(local)
                    assert np.all(value <= covers[task][label][qids, None]+2e-13)
                    for field, values in [('gained', gain), ('displaced', loss), ('extra_budget_share', share)]:
                        accounting[task][label][field][qids] = values
                    row['tasks'][task][label] = {'references': len(refs), 'ties': diagnostic,
                        'witness': witness(points, queries, *local, len(primary), budgets, [value, retained, gain, share]),
                        'decomposition_identity_error': error}
            seen[qids] += 1
        windows.append(row)
        write(folder/'progress.json', {'status': 'wide_context_placement_and_accounting', 'utc': now(), 'windows_complete': w+1, 'total': 16})
    assert np.all(seen == 1)
    idx = [budgets.index(b) for b in [15, 250]]
    np.testing.assert_array_equal(scores['current']['exclusive'][:, idx], bound(wide, 'fine-recall.f64.npy', wr))
    np.testing.assert_array_equal(covers['current']['exclusive'], bound(wide, 'source-route-coverage.f64.npy', wr))
    for label in ['exclusive', 'target', 'random']:
        np.testing.assert_allclose(covers['current'][label], bound(source, f'{label}-coverage.f64.npy', sr), atol=1e-14, rtol=0)
    controls = {}
    for label in ['parent100', 'whole250']:
        points = bound(wide, f'small_{label}-projected.f32.npy', wr)
        original_points = bound(H/'static-evaluation-v2'/key, f'{label}-projected.f32.npy')
        np.testing.assert_array_equal(points[:OLD], original_points[:OLD])
        np.testing.assert_array_equal(points[NREF:], original_points[OLD:])
        controls[label] = {}
        for task, truth in truths.items():
            values, check = sparse_scores(points[:NREF], points[NREF:], truth, budgets, witness_count=32)
            scores[task][label] = values
            controls[label][task] = check
        np.testing.assert_array_equal(scores['current'][label][:, [budgets.index(b) for b in [15, 250, 2000]]],
                                      bound(wide, f'small_{label}-recall.f64.npy', wr)[:, :3])
    columns, deltas = [], []
    for candidate, control in intent['primary_contrasts']:
        deltas.append(scores['current'][candidate]-scores['current'][control])
        columns.extend({'candidate': candidate, 'control': control, 'budget': b, 'truth': 'current1M'} for b in budgets)
    for bi, b in enumerate(old_budgets):
        j = budgets.index(4*b)
        deltas.append((scores['current']['target'][:, j]-scores['current']['exclusive'][:, j]
                       -(old_scores['target'][:, bi]-old_scores['exclusive'][:, bi]))[:, None])
        columns.append({'candidate': '1M_context_effect', 'control': '262K_context_effect',
                        'budget': 4*b, 'old_budget': b, 'truth': 'population_specific_source15'})
    differences = np.concatenate(deltas, axis=1)
    assert differences.shape == (NQ, 80)
    inference = analyze(name, key, differences, columns, intent['inference']['seed'], folder)
    for task in truths:
        for label, values in scores[task].items():
            assert np.all(np.diff(values, axis=1) >= -2e-13)
            np.save(folder/f'{task}-{label}-recall.f64.npy', values)
        for label, values in covers[task].items():
            np.save(folder/f'{task}-{label}-coverage.f64.npy', values)
        for label, fields in accounting[task].items():
            for field, values in fields.items():
                np.save(folder/f'{task}-{label}-{field}.f64.npy', values)
    labels_root = H/'cohorts-v1'/name
    labels_receipt = read(labels_root/'complete.json')
    assert sha(labels_root/'labels.json') == labels_receipt['files']['labels.json']
    labels = read(labels_root/'labels.json')
    labels['boundary'] = np.where(bound(H/'static-evaluation-v2'/key, 'query-boundary.bool.npy'), 'boundary', 'interior').tolist()
    descriptive = {}
    for axis, axis_labels in labels.items():
        values = np.asarray(axis_labels)
        descriptive[axis] = {}
        for group in np.unique(values):
            mask = values == group
            descriptive[axis][str(group)] = {'queries': int(mask.sum()), 'eligible': bool(mask.sum() >= 40),
                'current_truth': {arm: {field: a[mask].mean(0).tolist() for field, a in fields.items()}
                                  for arm, fields in accounting['current'].items()}}
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'budgets': budgets,
              'means': {task: {label: a.mean(0).tolist() for label, a in arms.items()} for task, arms in scores.items()},
              'mean_coverage': {task: {label: float(a.mean()) for label, a in arms.items()} for task, arms in covers.items()},
              'accounting': {task: {arm: {field: a.mean(0).tolist() for field, a in fields.items()} for arm, fields in arms.items()}
                             for task, arms in accounting.items()},
              'decomposition_cohorts_descriptive': descriptive, 'max_accounting_identity_error': max_identity,
              'source_truth_overlap': {'mean_shared_weight': float(shared_truth.mean()),
                'quantiles_0_25_50_75_100': np.quantile(shared_truth, [0, .25, .5, .75, 1]).tolist(),
                'mean_full_truth_inside_old_prefix': float(old_prefix_mass.mean())},
              'inference': inference, 'windows': windows, 'controls': controls,
              'old_prefix_context_routes_and_all8budgets_replayed_bitexact': True,
              'full1M_exclusive_scores_and_coordinates_replayed_bitexact': True,
              'new_extra_placement_seconds_shared_arms': placement_seconds,
              'reference_copies_per_arm': sr['reference_copies_per_arm'],
              'reference_copy_payload_bytes_per_arm': sr['reference_copies_per_arm']*(d*4+4),
              'new_search_seconds': sr['seconds'],
              'bindings': {str(p/'complete.json'): sha(p/'complete.json') for p in
                           [source, wide, old_context, old_source, old_budget, global_source, original_source]},
              'files': {p.name: sha(p) for p in folder.glob('*.npy')},
              'seconds': time.monotonic()-tick, 'scope': intent['inference']['scope'],
              'fixed_truth_diagnostic': 'Original source15 scored against full1M candidates, separate from primary1Msource15. Increasing point competition can be distinguished from replacing source neighbors; no semantic quality claim.'}
    write(folder/'complete.json', result)
    assert artifact_bytes([out, H/'wide-context-source-v1']) <= intent['resources']['extra_artifact_cap_gib']*2**30
    return {'name': name, 'dimension': d, 'seconds': result['seconds'], 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'wide-context-budget-intent-v1.json')
    write(out/'intent.json', intent)
    write(out/'math-qualification.json', fixture())
    jobs = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    first = one(*jobs[0], out)
    remaining = sum(1 if d == 2 else 2 for _, d in jobs[1:])
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(),
        **timing_gate(first['seconds'], remaining, 2, 7200)})
    records = [first]
    write(out/'progress.json', {'status': 'wide_context_budget_cases', 'utc': now(), 'complete': 1, 'total': 8})
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in jobs[1:]]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'wide_context_budget_cases', 'utc': now(), 'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
