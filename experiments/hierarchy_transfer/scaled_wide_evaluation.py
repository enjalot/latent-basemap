"""Same larger-support hierarchy allocations, evaluated on the fixed 1M reference roles."""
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
from scaled_math import ALLOCATIONS, placement_check, view_scores, timing_gate
from wide_evaluation import qualify_placement
from wide_context_math import bound, sparse_scores, artifact_bytes, OLD, NREF, NQ
from followup_stats import analyze


def one(name, d, out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, d, Path(out))


def inner(name, d, out):
    tick = time.monotonic()
    intent = read(H/'scaled-wide-evaluation-intent-v1.json')
    budgets = intent['budgets']
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    parent, local, narrow, source, oldsource, wide = (H/stage/key for stage in
        ['scaled-parents-v1', 'scaled-local-maps-v1', 'scaled-evaluation-v1',
         'scaled-wide-source-v1', 'scaled-local-source-v1', 'wide-evaluation-v2'])
    pr, lr, nr, sr, osr, wr = [read(p/'complete.json') for p in [parent, local, narrow, source, oldsource, wide]]
    assert sr['parent_receipt_sha256'] == lr['parent_receipt_sha256'] == nr['parent_receipt_sha256'] == sha(parent/'complete.json')
    assert sr['original_source_receipt_sha256'] == lr['source_receipt_sha256'] == nr['local_source_receipt_sha256'] == sha(oldsource/'complete.json')
    assert nr['local_fit_receipt_sha256'] == sha(local/'complete.json')
    global_source = H/'wide-source-v2'/name
    gr = read(global_source/'complete.json')
    assert sr['global_source_receipt_sha256'] == wr['source_receipt_sha256'] == sha(global_source/'complete.json')
    assert nr['global_source_receipt_sha256'] == gr['support_qualification']['large']['original_support_neighbors_receipt_sha256']
    nn = bound(global_source, 'large-nearest.i32.npy', gr, mmap=True)
    cosine = bound(global_source, 'large-cosine.f64.npy', gr, mmap=True)
    truth_files = ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']
    truth = tuple(bound(global_source, f, gr) for f in truth_files)
    original_truth = tuple(bound(H/'source-search-v1'/name, f) for f in truth_files)
    scores, globals_, costs = {}, {}, {}
    for label, filename in [('parent100', 'parent100.f32.npy'), ('flat250_restart', 'flat250-restart.f32.npy')]:
        guard()
        fixed = bound(parent, filename, pr)
        old = bound(narrow, f'{label}-projected.f32.npy', nr)
        positions = np.r_[np.arange(4), NREF+np.arange(4), OLD+np.arange(4)]
        mixed = qualify_placement(fixed, nn[positions], cosine[positions], np.r_[old[:4], old[OLD:OLD+4]], 8)
        chosen, expected, canary = placement_check(fixed, nn[OLD:NREF], cosine[OLD:NREF])
        points = np.empty((NREF+NQ, d), np.float32)
        points[:OLD], points[NREF:] = old[:OLD], old[OLD:]
        start = time.monotonic()
        def progress(done, total):
            write(folder/'progress.json', {'status': 'scaled_wide_global_projection', 'utc': now(), 'arm': label, 'rows': done, 'total': total})
        points[OLD:NREF] = project(fixed, nn[OLD:NREF], cosine[OLD:NREF], batch=256, parallel=True, progress=progress)
        seconds = time.monotonic()-start
        np.testing.assert_array_equal(points[OLD+chosen], expected)
        np.testing.assert_array_equal(points[:OLD], old[:OLD])
        np.testing.assert_array_equal(points[NREF:], old[OLD:])
        replay, _ = sparse_scores(points[:OLD], points[NREF:], original_truth, nr['budgets'], witness_count=32)
        np.testing.assert_array_equal(replay, bound(narrow, f'{label}-recall.f64.npy', nr))
        values, checked = sparse_scores(points[:NREF], points[NREF:], truth, budgets, witness_count=32)
        np.save(folder/f'{label}-projected.f32.npy', points)
        np.save(folder/f'{label}-recall.f64.npy', values)
        scores[label] = values
        globals_[label] = {'extra_projection_seconds': seconds, 'old_projection_seconds': nr['global_maps'][label]['placement_seconds'],
                           'mixed_placement': mixed, 'new_input_placement': canary, 'production_matches_new_witnesses': True,
                           'old_prefix_coordinates_and_scores_bitexact': True, 'score_witness': checked}
    for label, oldlabel in [('parent200', 'large_coarse200'), ('flat263_long', 'large_flat263long')]:
        values = bound(wide, f'{oldlabel}-recall.f64.npy', wr)
        assert wr['budgets'] == budgets
        points = bound(wide, f'{oldlabel}-projected.f32.npy', wr)
        oldpoints = bound(narrow, f'{label}-projected.f32.npy', nr)
        np.testing.assert_array_equal(points[:OLD], oldpoints[:OLD])
        np.testing.assert_array_equal(points[NREF:], oldpoints[OLD:])
        for ending in ['-projected.f32.npy', '-recall.f64.npy']:
            os.link(wide/(oldlabel+ending), folder/(label+ending))
        scores[label] = values
        globals_[label] = {'reused_full1M_map': oldlabel, 'reused_evaluation_receipt_sha256': sha(wide/'complete.json'),
                           'old_prefix_coordinates_bitexact': True, 'extra_projection_seconds': 0,
                           'previously_measured_extra_projection_seconds': wr['global_checks'][oldlabel]['extra_projection_seconds']}
    fine_receipts = {}
    for allocation, parent_label in zip(ALLOCATIONS, ['parent100', 'parent200']):
        part = folder/allocation
        part.mkdir()
        newroot, oldroot, fitroot, priorroot = source/allocation, oldsource/allocation, local/allocation, narrow/allocation
        newr, oldr, fitr, priorr = [read(p/'complete.json') for p in [newroot, oldroot, fitroot, priorroot]]
        assert sr['allocation_receipts'][allocation] == sha(newroot/'complete.json')
        assert newr['old_source_allocation_receipt_sha256'] == fitr['source_receipt_sha256'] == priorr['source_receipt_sha256'] == sha(oldroot/'complete.json')
        assert lr['allocation_receipts'][allocation] == priorr['local_fit_receipt_sha256'] == sha(fitroot/'complete.json')
        route = bound(newroot, 'route.u8.npy', newr)
        oldroute = bound(oldroot, 'route.u8.npy', oldr)
        np.testing.assert_array_equal(route[:OLD], oldroute[:OLD])
        np.testing.assert_array_equal(route[NREF:], oldroute[OLD:])
        oldviews = bound(priorroot, 'per-view-raw.f32.npy', priorr)
        views = np.empty((NREF+NQ, d), np.float32)
        views[:OLD], views[NREF:] = oldviews[:OLD], oldviews[OLD:]
        fine, cov, replay = np.empty((NQ, 2)), np.empty(NQ), np.empty((NQ, 2))
        seen, seenq = np.zeros(NREF-OLD, np.uint8), np.zeros(NQ, np.uint8)
        checks, seconds = [], 0.
        for w in range(16):
            guard()
            root, oldwindow = newroot/f'w{w:02d}', oldroot/f'w{w:02d}'
            r, oldwr = read(root/'complete.json'), read(oldwindow/'complete.json')
            assert r == newr['windows'][w] and r['original_window_receipt_sha256'] == sha(oldwindow/'complete.json')
            assert fitr['fits'][w]['graph_receipt_sha256'] == sha(oldwindow/'complete.json')
            assert r['window_ids_sha256'] == oldwr['window_ids_sha256']
            positions = bound(root, 'extra-positions.i32.npy', r)
            np.testing.assert_array_equal(positions, np.flatnonzero(route[OLD:NREF] == w)+OLD)
            nearest, cos = bound(root, 'nearest.i32.npy', r), bound(root, 'cosine.f64.npy', r)
            oldpos = bound(oldwindow, 'assigned-positions.i32.npy', oldwr)
            oldnn = bound(oldwindow, 'nearest.i32.npy', oldwr, mmap=True)
            oldcos = bound(oldwindow, 'support-cosine.f64.npy', oldwr, mmap=True)
            fixed = bound(fitroot, f'w{w:02d}-raw.f32.npy', fitr)
            chosen, expected, canary = placement_check(fixed, nearest, cos)
            a, b = min(4, len(oldnn)), min(4, len(nearest))
            mixed = qualify_placement(fixed, np.r_[oldnn[:a], nearest[:b]], np.r_[oldcos[:a], cos[:b]], oldviews[oldpos[:a]], a) if a+b else {'empty_window': True}
            start = time.monotonic()
            newpoints = project(fixed, nearest, cos, batch=256, parallel=True) if len(positions) else np.empty((0, d), np.float32)
            seconds += time.monotonic()-start
            np.testing.assert_array_equal(newpoints[chosen], expected)
            views[positions] = newpoints
            seen[positions-OLD] += 1
            refids, qids = np.flatnonzero(route[:NREF] == w), np.flatnonzero(route[NREF:] == w)
            if len(qids):
                fine[qids], cov[qids], diagnostic = view_scores(refids, views[refids], qids, views[NREF+qids], *truth, global_references=NREF)
                prefix = refids[refids < OLD]
                replay[qids], _, replay_check = view_scores(prefix, views[prefix], qids, views[NREF+qids], *original_truth, global_references=NREF)
                seenq[qids] += 1
            else:
                diagnostic, replay_check = {'no_queries': True}, {'no_queries': True}
            checks.append({'window': w, 'extra_references': len(positions), 'references': len(refids), 'queries': len(qids),
                           'new_input_placement': canary, 'mixed_old_new_placement': mixed,
                           'production_matches_new_witnesses': True, 'score_audit': diagnostic, 'prefix_score_audit': replay_check})
            write(folder/'progress.json', {'status': 'scaled_wide_fine_projection', 'utc': now(), 'allocation': allocation,
                                          'windows_complete': w+1, 'total': 16})
        assert np.all(seen == 1) and np.all(seenq == 1) and np.isfinite(views).all()
        np.testing.assert_array_equal(views[:OLD], oldviews[:OLD])
        np.testing.assert_array_equal(views[NREF:], oldviews[OLD:])
        np.testing.assert_array_equal(replay, bound(priorroot, 'fine-recall.f64.npy', priorr))
        for filename, value in [('per-view-raw.f32.npy', views), ('fine-recall.f64.npy', fine), ('source-route-coverage.f64.npy', cov)]:
            np.save(part/filename, value)
        scores[allocation] = np.column_stack([fine[:, 0], scores[parent_label][:, 1:]])
        np.save(folder/f'{allocation}-recall.f64.npy', scores[allocation])
        costs[allocation] = {**nr['policy_costs'][allocation], 'additional_fine_placement_seconds': seconds,
                            'additional_parent_placement_seconds': globals_[parent_label].get('previously_measured_extra_projection_seconds', globals_[parent_label]['extra_projection_seconds']),
                            'additional_source_search_seconds': sum(v['seconds'] for v in newr['windows']),
                            'shared_wide_source_stage_seconds': gr['seconds'],
                            'full_reference_and_query_coordinate_payload_bytes': 2*(NREF+NQ)*d*4,
                            'route_ID_bytes': NREF+NQ, 'scope': 'Original fit/search/placement costs retained; new reference projection added. Shared-host times, not a full deployment forecast.'}
        result = {'status': 'complete', 'utc': now(), 'fine_means': fine.mean(0).tolist(), 'mean_source_route_coverage': float(cov.mean()),
                  'windows': checks, 'extra_projection_seconds': seconds, 'old_reference_and_query_coordinates_and_scores_bitexact': True,
                  'source_receipt_sha256': sha(newroot/'complete.json'), 'local_fit_receipt_sha256': sha(fitroot/'complete.json'),
                  'files': {p.name: sha(p) for p in part.glob('*.npy')}, 'policy_cost': costs[allocation]}
        write(part/'complete.json', result)
        fine_receipts[allocation] = sha(part/'complete.json')
    for label in ['flat250_restart', 'flat263_long']:
        costs[label] = {**nr['policy_costs'][label],
                        'old_placement_seconds': nr['global_maps'][label]['placement_seconds'],
                        'additional_placement_seconds': globals_[label].get('previously_measured_extra_projection_seconds', globals_[label]['extra_projection_seconds']),
                        'coordinate_payload_bytes': (NREF+NQ)*d*4,
                        'shared_wide_source_stage_seconds': gr['seconds'],
                        'scope': 'Measured shared source stage serves both training sizes and truth; never count its whole time as isolated deployment search or sum it across policies.'}
    pairs = [(a, b) for a in ALLOCATIONS for b in ['flat250_restart', 'flat263_long']]+[(ALLOCATIONS[1], ALLOCATIONS[0])]
    columns, differences = [], []
    for candidate, control in pairs:
        differences.append(scores[candidate]-scores[control])
        columns.extend({'candidate': candidate, 'control': control, 'budget': b} for b in budgets)
    delta = np.concatenate(differences, axis=1)
    assert delta.shape == (NQ, 25)
    inference = analyze(name, key, delta, columns, intent['inference']['seed'], folder)
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'budgets': budgets,
              'means': {label: values.mean(0).tolist() for label, values in scores.items()}, 'inference': inference,
              'global_maps': globals_, 'fine_receipts': fine_receipts, 'policy_costs': costs,
              'policy_nonmonotone_query_fraction': {a: float(np.mean(np.any(np.diff(scores[a], axis=1) < -2e-13, axis=1))) for a in ALLOCATIONS},
              'bindings': {str(p/'complete.json'): sha(p/'complete.json') for p in [parent, local, narrow, source, oldsource, wide, global_source]},
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
              'scope': intent['inference']['scope']}
    write(folder/'complete.json', result)
    assert artifact_bytes([out, H/'scaled-wide-source-v1']) <= intent['resources']['extra_artifact_cap_gib']*2**30
    return {'name': name, 'dimension': d, 'seconds': result['seconds'], 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'scaled-wide-evaluation-intent-v1.json')
    write(out/'intent.json', intent)
    jobs = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    records = [one(*jobs[0], out)]
    remaining = sum(1 if d == 2 else 2 for _, d in jobs[1:])
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **timing_gate(records[0]['seconds'], remaining, 2, 7200)})
    write(out/'progress.json', {'status': 'scaled_wide_evaluation_cases', 'utc': now(), 'complete': 1, 'total': 8})
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in jobs[1:]]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'scaled_wide_evaluation_cases', 'utc': now(), 'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
