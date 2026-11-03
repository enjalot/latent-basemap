"""Controlled bridge from global insertion to local insertion and assembly."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, PRIOR, C, guard, read, write, sha, now
from projection import project
from score_math import map_recall, audit, BUDGETS
from followup_stats import analyze
from scaled_math import bound, view_scores, placement_check, timing_gate
from assembly_math import transform, qualify_transform
from placement_mechanism_math import ARMS, CHAIN, remap, remap_audit, initialization_probe


def fine_score(coordinates, route, truth, expected_coverage):
    ip, ids, mass = truth
    values, coverage = np.empty((2048, 2)), np.empty(2048)
    seen = np.zeros(2048, np.uint8)
    witnesses = []
    for w in range(16):
        guard()
        refs = np.flatnonzero(route[:262144] == w)
        queries = np.flatnonzero(route[262144:] == w)
        if len(queries):
            v, c, check = view_scores(refs, coordinates[refs], queries, coordinates[262144+queries], ip, ids, mass)
            values[queries], coverage[queries] = v, c
            seen[queries] += 1
        else:
            check = {'no_queries': True}
        witnesses.append({'window': w, 'references': len(refs), 'queries': len(queries), 'check': check})
    assert np.all(seen == 1)
    np.testing.assert_array_equal(coverage, expected_coverage)
    return values, witnesses


def one(name, d, out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, d, Path(out))


def inner(name, d, out):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    roots = {n: H/s/key for n, s in [('parent', 'parent-maps-v2'), ('local', 'local-maps-v2'),
             ('neighbor', 'zoom-neighbors-v1'), ('zoom', 'zoom-evaluation-v1'), ('static', 'static-evaluation-v2'),
             ('assembly', 'local-assembly-v1')]}
    receipts = {n: read(p/'complete.json') for n, p in roots.items()}
    source = H/'source-search-v1'/name
    sr = read(source/'complete.json')
    assert receipts['static']['source_search_receipt_sha256'] == receipts['zoom']['source_search_receipt_sha256'] == sha(source/'complete.json')
    assert receipts['assembly']['source_receipt_sha256'] == sha(source/'complete.json')
    for n in ['parent', 'local', 'neighbor', 'zoom', 'static']:
        assert receipts['assembly']['input_receipts'][str(roots[n]/'complete.json')] == sha(roots[n]/'complete.json')
    assert receipts['zoom']['zoom_neighbor_receipt_sha256'] == sha(roots['neighbor']/'complete.json')
    routepath = roots['neighbor']/'route.u8.npy'
    assert sha(routepath) == receipts['neighbor']['route_sha256']
    route = np.load(routepath)
    truth = tuple(bound(source, f, sr) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy'])
    coordinate = bound(roots['local'], 'stitched.f64.npy', receipts['local']).astype(np.float32)
    assert coordinate.shape == (65536, d)
    global_nn, global_cos = bound(source, 'nearest-support.i32.npy', sr), bound(source, 'support-cosine.f64.npy', sr)
    endpoints = {'S_global_stitched': bound(roots['static'], 'stitched-projected.f32.npy', receipts['static']),
                 'E_raw_original_then_align': bound(roots['assembly'], 'local_stitch-projected.f32.npy', receipts['assembly'])}
    chosen, expected, global_replay = placement_check(coordinate, global_nn, global_cos)
    np.testing.assert_array_equal(endpoints[CHAIN[0]][chosen], expected)
    raw_old = bound(roots['zoom'], 'per-view-raw.f32.npy', receipts['zoom'])
    oldfine = bound(roots['zoom'], 'fine-recall.f64.npy', receipts['zoom'])
    coverage = bound(roots['zoom'], 'source-route-coverage.f64.npy', receipts['zoom'])
    replay, raw_fine_checks = fine_score(raw_old, route, truth, coverage)
    np.testing.assert_array_equal(replay, oldfine)
    outputs = {a: np.empty((264192, d), np.float32) for a in ARMS}
    seen = np.zeros(264192, np.uint8)
    placement_seconds = {a: 0. for a in ARMS}
    alignment_seconds, windows = 0., []
    for w in range(16):
        guard()
        root = roots['neighbor']/f'w{w:02d}'
        nr = read(root/'complete.json')
        positions = bound(root, 'assigned-positions.i32.npy', nr)
        np.testing.assert_array_equal(positions, np.flatnonzero(route == w))
        nn, cosine = bound(root, 'nearest.i32.npy', nr), bound(root, 'cosine.f64.npy', nr)
        window_ids = bound(roots['parent'], f'window{w:02d}-ids.i32.npy', receipts['parent'])
        core = bound(roots['parent'], f'window{w:02d}-core.i32.npy', receipts['parent'])
        np.testing.assert_array_equal(window_ids[:len(core)], core)
        assert nr['training_window_ids_sha256'] == sha(roots['parent']/f'window{w:02d}-ids.i32.npy')
        order, sorted_ids, local_nn, mapped_nn = remap(window_ids, nn)
        mapping_check = remap_audit(window_ids, nn, order, sorted_ids, local_nn, mapped_nn)
        raw = bound(roots['local'], f'w{w:02d}-raw.f32.npy', receipts['local'])
        aligned64 = bound(roots['local'], f'w{w:02d}-aligned.f64.npy', receipts['local'])
        parameters = receipts['local']['fits'][w]['alignment']
        np.testing.assert_array_equal(transform(raw, parameters), aligned64)
        aligned = aligned64.astype(np.float32)
        np.testing.assert_array_equal(aligned[:len(core)], coordinate[core])
        local_stitched = coordinate[sorted_ids]
        local_aligned, local_raw = aligned[order], raw[order]
        initialization = initialization_probe(coordinate, local_stitched, sorted_ids, mapped_nn, local_nn, cosine)
        original_probe, original_points, old_local_replay = placement_check(raw, nn, cosine)
        np.testing.assert_array_equal(original_points, raw_old[positions[original_probe]])
        np.testing.assert_array_equal(transform(raw_old[positions], parameters).astype(np.float32), endpoints[CHAIN[-1]][positions])
        contexts = [(coordinate, mapped_nn), (local_stitched, local_nn), (local_aligned, local_nn), (local_raw, local_nn)]
        canaries = {}
        for a, (reference, nearest) in zip(ARMS, contexts):
            probe, want, check = placement_check(reference, nearest, cosine)
            t = time.monotonic()
            placed = project(reference, nearest, cosine, batch=256, parallel=True)
            placement_seconds[a] += time.monotonic()-t
            np.testing.assert_array_equal(placed[probe], want)
            if a == 'D_raw_sorted_then_align':
                t = time.monotonic()
                value64 = transform(placed, parameters)
                geometry = qualify_transform(placed, parameters, observed=value64)
                placed = value64.astype(np.float32)
                alignment_seconds += time.monotonic()-t
                check['post_placement_similarity'] = geometry
            outputs[a][positions] = placed
            canaries[a] = check
        halo_delta = aligned[len(core):].astype(np.float64)-coordinate[window_ids[len(core):]]
        windows.append({'window': w, 'positions': len(positions), 'source_receipt_sha256': sha(root/'complete.json'),
                        'remapping': mapping_check, 'matched_A_B_initialization': initialization,
                        'old_local_placement_replay': old_local_replay, 'new_placement_canaries': canaries,
                        'C_B_core_FP32_coordinates_exact': True,
                        'halo_coordinate_disagreement_norm_quantiles': np.quantile(np.linalg.norm(halo_delta, axis=1), [0, .5, .9, .99, 1]).tolist()})
        seen[positions] += 1
        write(folder/'progress.json', {'status': 'placement_bridge', 'utc': now(), 'windows_complete': w+1, 'total': 16})
    assert np.all(seen == 1)
    global_scores = {CHAIN[0]: bound(roots['static'], 'stitched-recall.f64.npy', receipts['static']),
                     CHAIN[-1]: bound(roots['assembly'], 'local_stitch-recall.f64.npy', receipts['assembly'])}
    whole = bound(roots['static'], 'whole250-recall.f64.npy', receipts['static'])
    fine_scores, score_records = {}, {}
    for a in CHAIN:
        guard()
        points = endpoints[a] if a in endpoints else outputs[a]
        t = time.monotonic()
        if a in ARMS:
            assert np.isfinite(points).all()
            np.save(folder/f'{a}-projected.f32.npy', points)
            values, ties = map_recall(points[:262144], points[262144:], *truth, workers=2)
            distance_check = audit(points[:262144], points[262144:], *truth, values)
            global_scores[a] = values
        else:
            ties, distance_check = [], {'exact_reuse_of_qualified_global_score': True}
        fine, fine_checks = fine_score(points, route, truth, coverage)
        fine_scores[a] = fine
        np.save(folder/f'{a}-recall.f64.npy', global_scores[a])
        np.save(folder/f'{a}-fine-recall.f64.npy', fine)
        score_records[a] = {'global_means': global_scores[a].mean(0).tolist(), 'fine_means': fine.mean(0).tolist(),
                            'covered_but_not_retrieved_mass': (coverage[:, None]-fine).mean(0).tolist(),
                            'ties': ties, 'global_distance_witnesses': distance_check, 'fine_distance_witnesses': fine_checks,
                            'score_seconds': time.monotonic()-t}
    columns, differences = [], []
    for candidate, control in zip(CHAIN[1:], CHAIN[:-1]):
        for j, b in enumerate(BUDGETS):
            columns.append({'candidate': candidate, 'control': control, 'space': 'global', 'budget': b})
            differences.append(global_scores[candidate][:, j]-global_scores[control][:, j])
    for candidate, control in zip(CHAIN[1:], CHAIN[:-1]):
        for j, b in enumerate([15, 250]):
            columns.append({'candidate': candidate, 'control': control, 'space': 'exclusive_fine', 'budget': b})
            differences.append(fine_scores[candidate][:, j]-fine_scores[control][:, j])
    for candidate in ARMS:
        for j, b in enumerate(BUDGETS):
            columns.append({'candidate': candidate, 'control': 'whole250', 'space': 'global', 'budget': b})
            differences.append(global_scores[candidate][:, j]-whole[:, j])
    delta = np.column_stack(differences)
    assert delta.shape == (2048, 46)
    np.save(folder/'query-delta.f64.npy', delta)
    inference = analyze(name, key, delta, columns, 202610182230, folder)
    rounding = fine_scores[CHAIN[-1]]-oldfine
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'maps': score_records,
              'inference': inference, 'windows': windows, 'global_stitched_actual_placement_replay': global_replay,
              'original_raw_fine_scores_replayed_exactly': True, 'raw_fine_replay_witnesses': raw_fine_checks,
              'aligned_FP32_vs_raw_original_fine_rounding': {'mean_delta': rounding.mean(0).tolist(),
                                                           'max_absolute_delta': np.max(abs(rounding), axis=0).tolist(),
                                                           'changed_query_budget_values': int(np.count_nonzero(rounding))},
              'mean_source_route_coverage': float(coverage.mean()), 'whole250_means': whole.mean(0).tolist(),
              'placement_seconds': placement_seconds, 'D_alignment_seconds': alignment_seconds,
              'training_row_epochs_shared': 250*65536, 'new_fits': 0, 'new_source_searches': 0,
              'one_static_map_coordinate_bytes_per_million': 1000000*d*4,
              'source_receipt_sha256': sha(source/'complete.json'),
              'input_receipts': {n: {'path': str(p/'complete.json'), 'sha256': sha(p/'complete.json')} for n, p in roots.items()},
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
              'scope': 'Registered mechanism chain; B changes negative population/index modulus, C halo coordinates, D placement frame/scale and coordinate-dependent RNG, E index permutation. Fixed development roles; no seed-independent or full-corpus claim.'}
    write(folder/'complete.json', result)
    return {'name': name, 'dimension': d, 'seconds': result['seconds'], 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'placement-mechanism-intent-v1.json')
    assert sha(PRIOR/'code-v120/umap_frozen_transform.py') == intent['bindings']['legacy_insert_sha256']
    assert sha(C/'window-umap-source-v1/umap/layouts.py') == intent['bindings']['vendor_layouts_sha256']
    for root in [PRIOR/'code-v120', C/'window-umap-source-v1']:
        for filename, digest in read(root/'manifest.json').items():
            assert sha(root/filename) == digest
    write(out/'intent.json', intent)
    cases = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    first = one(*cases[0], str(out))
    gate = timing_gate(first['seconds'], sum(d/2 for _, d in cases[1:]), 4, 3600)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    records = [first]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'placement_mechanism_cases', 'utc': now(), 'complete': len(records), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
                              'cases': records, 'first_case_timing_gate': gate})


if __name__ == '__main__':
    run()
