"""Fixed 262K hierarchy policies and 20-contrast query-family comparisons."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from projection import project
from score_math import map_recall, audit, BUDGETS
from followup_stats import analyze
from scaled_math import ALLOCATIONS, bound, placement_check, view_scores


def one(name, d, out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, d, Path(out))


def inner(name, d, out):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    parent = H/'scaled-parents-v1'/key
    local = H/'scaled-local-maps-v1'/key
    search = H/'scaled-local-source-v1'/key
    global_search = H/'large-source-search-v1'/name
    large_eval = H/'large-evaluation-v1'/key
    pr, lr, sr, gr, er = (read(p/'complete.json') for p in [parent, local, search, global_search, large_eval])
    assert lr['parent_receipt_sha256'] == sr['parent_receipt_sha256'] == sha(parent/'complete.json')
    assert lr['source_receipt_sha256'] == sha(search/'complete.json')
    assert sr['source_receipt_sha256'] == er['source_receipt_sha256'] == sha(global_search/'complete.json')
    assert er['fit_receipt_sha256'] == pr['large_fit_receipt_sha256'] == sha(H/'large-maps-v1'/key/'complete.json')
    assert sr['role_receipt_sha256'] == gr['role_receipt_sha256'] == sha(H/'evaluation-panels-v1'/name/'complete.json')
    original = H/'source-search-v1'/name
    assert gr['unchanged_truth_receipt_sha256'] == sha(original/'complete.json')
    for filename in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']:
        assert gr['files'][filename] == read(original/'complete.json')['files'][filename]
    nn, cosine = bound(global_search, 'nearest-support.i32.npy', gr), bound(global_search, 'support-cosine.f64.npy', gr)
    ip, ids, mass = (bound(global_search, p, gr) for p in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy'])
    nref, nq = 262144, 2048
    scores, records = {}, {}
    for label, coordinate_file in [('parent100', 'parent100.f32.npy'), ('flat250_restart', 'flat250-restart.f32.npy')]:
        guard()
        coordinate = bound(parent, coordinate_file, pr)
        chosen, expected, canary = placement_check(coordinate, nn, cosine)
        start = time.monotonic()
        def progress(done, total):
            write(folder/'progress.json', {'status': 'scaled_global_placement', 'utc': now(), 'label': label, 'rows': done, 'total': total})
        points = project(coordinate, nn, cosine, batch=256, parallel=True, progress=progress)
        placement_seconds = time.monotonic()-start
        np.testing.assert_array_equal(points[chosen], expected)
        np.save(folder/f'{label}-projected.f32.npy', points)
        start = time.monotonic()
        values, ties = map_recall(points[:nref], points[nref:], ip, ids, mass, workers=2)
        witness = audit(points[:nref], points[nref:], ip, ids, mass, values)
        np.save(folder/f'{label}-recall.f64.npy', values)
        scores[label] = values
        records[label] = {'means': values.mean(0).tolist(), 'placement_seconds': placement_seconds,
                          'score_seconds': time.monotonic()-start, 'placement_canary': canary,
                          'production_placement_bit_exact_to_witnesses': True, 'distance_witness': witness, 'ties': ties}
    for label, old_label in [('parent200', 'coarse200'), ('flat263_long', 'flat263-long')]:
        values = bound(large_eval, f'{old_label}-recall.f64.npy', er)
        for ending in ['-recall.f64.npy', '-projected.f32.npy']:
            filename = old_label+ending
            assert sha(large_eval/filename) == er['files'][filename]
            os.link(large_eval/filename, folder/(label+ending))
        scores[label] = values
        records[label] = {'means': values.mean(0).tolist(), 'exact_reuse': str(large_eval),
                          'old_label': old_label, 'evaluation_receipt_sha256': sha(large_eval/'complete.json'),
                          'placement_seconds': er['maps'][old_label]['projection_seconds'], 'new_placement_seconds': 0}
    fine_records, costs, routes = {}, {}, {}
    for allocation, parent_label in zip(ALLOCATIONS, ['parent100', 'parent200']):
        part = folder/allocation
        part.mkdir()
        local_part, source_part = local/allocation, search/allocation
        lpr, spr = read(local_part/'complete.json'), read(source_part/'complete.json')
        assert sha(local_part/'complete.json') == lr['allocation_receipts'][allocation]
        assert sha(source_part/'complete.json') == sr['allocation_receipts'][allocation] == lpr['source_receipt_sha256']
        route = bound(source_part, 'route.u8.npy', spr)
        routes[allocation] = route
        views = np.empty((nref+nq, d), np.float32)
        fine, coverage = np.empty((nq, 2)), np.empty(nq)
        seen_points, seen_queries = np.zeros(nref+nq, np.uint8), np.zeros(nq, np.uint8)
        windows, placement_seconds, score_seconds = [], 0., 0.
        for w in range(16):
            guard()
            root = source_part/f'w{w:02d}'
            wr = read(root/'complete.json')
            assert wr == spr['windows'][w]
            assert lpr['fits'][w]['graph_receipt_sha256'] == sha(root/'complete.json')
            positions = bound(root, 'assigned-positions.i32.npy', wr)
            np.testing.assert_array_equal(positions, np.flatnonzero(route == w))
            pn, pc = bound(root, 'nearest.i32.npy', wr), bound(root, 'support-cosine.f64.npy', wr)
            coordinate = bound(local_part, f'w{w:02d}-raw.f32.npy', lpr)
            chosen, expected, canary = placement_check(coordinate, pn, pc)
            start = time.monotonic()
            points = project(coordinate, pn, pc, batch=256, parallel=True)
            placement_seconds += time.monotonic()-start
            np.testing.assert_array_equal(points[chosen], expected)
            views[positions] = points
            seen_points[positions] += 1
            refids = positions[positions < nref]
            qids = positions[positions >= nref]-nref
            count = len(refids)
            assert np.all(positions[:count] == refids)
            if len(qids):
                start = time.monotonic()
                values, cov, diagnostic = view_scores(refids, points[:count], qids, points[count:], ip, ids, mass)
                score_seconds += time.monotonic()-start
                fine[qids], coverage[qids] = values, cov
                seen_queries[qids] += 1
            else:
                diagnostic = {'no_queries': True}
            windows.append({'window': w, 'references': count, 'queries': len(qids), 'placement_canary': canary,
                            'production_placement_bit_exact_to_witnesses': True, 'score_audit': diagnostic,
                            'source_receipt_sha256': sha(root/'complete.json'), 'fit_coordinates_sha256': sha(local_part/f'w{w:02d}-raw.f32.npy')})
            write(folder/'progress.json', {'status': 'scaled_fine_placement', 'utc': now(), 'allocation': allocation,
                                          'windows_complete': w+1, 'total': 16})
        assert np.all(seen_points == 1) and np.all(seen_queries == 1)
        assert np.isfinite(views).all() and np.isfinite(fine).all()
        for filename, array in [('per-view-raw.f32.npy', views), ('fine-recall.f64.npy', fine), ('source-route-coverage.f64.npy', coverage)]:
            np.save(part/filename, array)
        values = np.column_stack([fine[:, 0], scores[parent_label][:, 1:]])
        np.save(folder/f'{allocation}-recall.f64.npy', values)
        scores[allocation] = values
        parent_fit = pr['parent100_fit'] if parent_label == 'parent100' else pr['parent200_reused_fit']
        costs[allocation] = {'training_row_epochs': lpr['total_row_epochs'],
                             'parent_fit_seconds': parent_fit['seconds'], 'local_fit_seconds': sum(x['fit']['seconds'] for x in lpr['fits']),
                             'global_search_reused_seconds': read(global_search/'complete.json')['seconds'],
                             'local_graph_and_placement_search_seconds': sum(x['seconds'] for x in spr['windows']),
                             'parent_placement_seconds': records[parent_label]['placement_seconds'],
                             'fine_placement_seconds': placement_seconds, 'up_to_query_placements': 2,
                             'coordinate_and_route_bytes_per_million_if_both_levels_loaded': 1000000*(2*d*4+1),
                             'training_coordinate_payload_bytes': (262144+16*24576)*d*4,
                             'scope': 'Shared parent counted once; measured stage/fit times under contention, not equal edge work or deployment forecast. Search time includes qualification.'}
        r = {'status': 'complete', 'utc': now(), 'fine_means': fine.mean(0).tolist(), 'mean_source_route_coverage': float(coverage.mean()),
             'windows': windows, 'placement_seconds': placement_seconds, 'score_seconds': score_seconds,
             'files': {p.name: sha(p) for p in part.glob('*.npy')}, 'policy_cost': costs[allocation],
             'source_receipt_sha256': sha(source_part/'complete.json'), 'local_fit_receipt_sha256': sha(local_part/'complete.json')}
        write(part/'complete.json', r)
        fine_records[allocation] = sha(part/'complete.json')
    columns, delta = [], []
    pairs = [(a, b) for a in ALLOCATIONS for b in ['flat250_restart', 'flat263_long']]+[(ALLOCATIONS[1], ALLOCATIONS[0])]
    for candidate, control in pairs:
        for j, budget in enumerate(BUDGETS):
            columns.append({'candidate': candidate, 'control': control, 'budget': budget})
            delta.append(scores[candidate][:, j]-scores[control][:, j])
    delta = np.column_stack(delta)
    assert delta.shape == (2048, 20)
    np.save(folder/'query-delta.f64.npy', delta)
    inference = analyze(name, key, delta, columns, 202610182130, folder)
    oldfits = read(H/'large-maps-v1'/key/'complete.json')
    costs['flat250_restart'] = {'training_row_epochs': pr['flat250_row_epochs'],
                               'fit_seconds': pr['parent100_fit']['seconds']+pr['flat_continuation150_fit']['seconds']}
    costs['flat263_long'] = {'training_row_epochs': oldfits['fits']['flat263long']['row_epochs'],
                            'fit_seconds': oldfits['fits']['flat263long']['seconds']}
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'budgets': BUDGETS,
              'rows': {'training': 262144, 'references': nref, 'queries': nq},
              'means': {n: v.mean(0).tolist() for n, v in scores.items()}, 'global_maps': records,
              'fine_receipts': fine_records, 'policy_costs': costs, 'inference': inference,
              'route_change_between_allocations': {'reference_fraction': float(np.mean(routes[ALLOCATIONS[0]][:nref] != routes[ALLOCATIONS[1]][:nref])),
                                                    'query_fraction': float(np.mean(routes[ALLOCATIONS[0]][nref:] != routes[ALLOCATIONS[1]][nref:])),
                                                    'scope': 'Different integer route labels; parent-derived windows are not necessarily spatially corresponding.'},
              'policy_nonmonotone_query_fraction': {a: float(np.mean(np.any(np.diff(scores[a], axis=1) < -1e-13, axis=1))) for a in ALLOCATIONS},
              'parent_receipt_sha256': sha(parent/'complete.json'), 'local_fit_receipt_sha256': sha(local/'complete.json'),
              'local_source_receipt_sha256': sha(search/'complete.json'), 'global_source_receipt_sha256': sha(global_search/'complete.json'),
              'reused_large_evaluation_receipt_sha256': sha(large_eval/'complete.json'),
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
              'scope': 'Fixed multi-view policy; allocation also changes parent geometry, partition and routes. Existing development queries; conditional comparisons, not full-corpus or campaign-wide evidence.'}
    write(folder/'complete.json', result)
    return {'name': name, 'dimension': d, 'seconds': result['seconds'], 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'scaled-hierarchy-allocation-intent-v1.json')
    write(out/'intent.json', intent)
    records = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n in intent['panels'] for d in intent['dimensions']]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'scaled_hierarchy_comparisons', 'utc': now(), 'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
