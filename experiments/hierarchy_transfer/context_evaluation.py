"""Extra reference context, equal-copy random controls, and unchanged query placement."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha
from projection import project, wrapper_single
from score_math import map_recall, audit, BUDGETS
from followup_stats import analyze


def view_scores(refids, coordinates, queryids, queries, ip, ids, mass, witness_count=8):
    assert len(refids) == len(coordinates) == len(np.unique(refids))
    inverse = np.full(262144, -1, np.int32)
    inverse[refids] = np.arange(len(refids))
    offsets, selected, weights = [0], [], []
    cov = []
    for q in queryids:
        lo, hi = ip[q:q+2]
        mapping = inverse[ids[lo:hi]]
        keep = mapping >= 0
        selected.append(mapping[keep])
        weights.append(mass[lo:hi][keep])
        offsets.append(offsets[-1]+int(keep.sum()))
        cov.append(float(mass[lo:hi][keep].sum()/15))
    offsets = np.asarray(offsets, np.int64)
    selected = np.concatenate(selected)
    weights = np.concatenate(weights)
    scores, diag = map_recall(coordinates, queries, offsets, selected, weights, workers=2, budgets=[15, 250])
    witness = audit(coordinates, queries, offsets, selected, weights, scores,
                    count=min(witness_count, len(queryids)), budgets=[15, 250])
    cov = np.asarray(cov)
    assert np.all(scores <= cov[:, None]+1e-13)
    return scores, cov, {'ties': diag, 'full_distance_witnesses': witness}


def one(name, d, out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, d, Path(out))


def inner(name, d, out):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    source = H/'context-source-v1'/key
    sr = read(source/'complete.json')
    for filename, digest in sr['files'].items():
        assert sha(source/filename) == digest
    target = np.load(source/'target-route.i16.npy')
    random = np.load(source/'random-route.i16.npy')
    extra_routes = {'target': target, 'random': random}
    old = H/'zoom-evaluation-v1'/key
    oldr = read(old/'complete.json')
    for filename in ['per-view-raw.f32.npy', 'fine-recall.f64.npy', 'source-route-coverage.f64.npy']:
        assert sha(old/filename) == oldr['files'][filename]
    views = np.load(old/'per-view-raw.f32.npy')
    hard = np.load(old/'fine-recall.f64.npy')
    old_neighbors = H/'zoom-neighbors-v1'/key
    assert sha(old_neighbors/'complete.json') == sr['original_neighbor_receipt_sha256']
    assert sha(old_neighbors/'route.u8.npy') == read(old_neighbors/'complete.json')['route_sha256']
    route = np.load(old_neighbors/'route.u8.npy')
    truth = H/'source-search-v1'/name
    assert sha(truth/'complete.json') == sr['source_receipt_sha256'] == oldr['source_search_receipt_sha256']
    truth_receipt = read(truth/'complete.json')
    truth_files = ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']
    for filename in truth_files:
        assert sha(truth/filename) == truth_receipt['files'][filename]
    ip, ids, mass = [np.load(truth/x) for x in truth_files]
    nref, nq = 262144, 2048
    values = {label: np.empty((nq, 2)) for label in ['target', 'random', 'exclusive_replay']}
    coverages = {label: np.empty(nq) for label in values}
    seen = np.zeros(nq, np.uint8)
    windows, projection_seconds = [], 0.
    for w in range(16):
        guard()
        part = source/f'w{w:02d}'
        pr = read(part/'complete.json')
        for filename, digest in pr['files'].items():
            assert sha(part/filename) == digest
        positions = np.load(part/'extra-positions.i32.npy')
        nn, cos = np.load(part/'nearest.i32.npy'), np.load(part/'cosine.f64.npy')
        fitroot = H/'local-maps-v2'/key
        fitpath = fitroot/f'w{w:02d}-raw.f32.npy'
        assert sha(fitpath) == read(fitroot/'complete.json')['files'][fitpath.name]
        coordinate = np.load(fitpath)
        if len(positions):
            probe_count = min(8, len(positions))
            probe = project(coordinate, nn[:probe_count], cos[:probe_count], batch=8, parallel=True)
            np.testing.assert_array_equal(probe, project(coordinate, nn[:probe_count], cos[:probe_count], batch=4, parallel=False))
            np.testing.assert_array_equal(probe[:1], wrapper_single(coordinate, nn[:1], cos[:1]))
            start = time.monotonic()
            extra_points = project(coordinate, nn, cos, batch=256, parallel=True)
            projection_seconds += time.monotonic()-start
        else:
            extra_points = np.empty((0, d), np.float32)
        np.save(folder/f'w{w:02d}-extra-union.f32.npy', extra_points)
        primary_refs = np.flatnonzero(route[:nref] == w)
        query_ids = np.flatnonzero(route[nref:] == w)
        queries = views[nref+query_ids]
        diagnostics = {}
        populations = {'exclusive_replay': len(primary_refs)}
        if len(query_ids):
            replay, cov, diag = view_scores(primary_refs, views[primary_refs], query_ids, queries, ip, ids, mass)
            np.testing.assert_array_equal(replay, hard[query_ids])
            values['exclusive_replay'][query_ids] = replay
            coverages['exclusive_replay'][query_ids] = cov
            diagnostics['exclusive_replay'] = diag
            for label, extra in extra_routes.items():
                mask = extra[positions] == w
                refs = np.r_[primary_refs, positions[mask]]
                points = np.concatenate([views[primary_refs], extra_points[mask]])
                scores, cov, diag = view_scores(refs, points, query_ids, queries, ip, ids, mass)
                values[label][query_ids] = scores
                coverages[label][query_ids] = cov
                diagnostics[label] = diag
                populations[label] = len(refs)
            seen[query_ids] += 1
        else:
            populations.update({label: len(primary_refs)+int(np.sum(extra[positions] == w)) for label, extra in extra_routes.items()})
        windows.append({'window': w, 'queries': len(query_ids), 'references': populations,
                        'extra_union_rows': len(positions), 'diagnostics': diagnostics,
                        'actual_extra_input_placement_parity': bool(len(positions)),
                        'local_fit_sha256': sha(fitpath), 'source_receipt_sha256': sha(part/'complete.json')})
        write(folder/'progress.json', {'status': 'context_projection_and_scores', 'utc': now(), 'complete_windows': w+1, 'total': 16})
    assert np.all(seen == 1)
    np.testing.assert_array_equal(values['exclusive_replay'], hard)
    for label in values:
        source_label = 'exclusive' if label == 'exclusive_replay' else label
        np.testing.assert_allclose(coverages[label], np.load(source/f'{source_label}-coverage.f64.npy'), rtol=0, atol=1e-14)
        np.save(folder/f'{label}-fine-recall.f64.npy', values[label])
        np.save(folder/f'{label}-coverage.f64.npy', coverages[label])
    static = H/'static-evaluation-v2'/key
    static_receipt = read(static/'complete.json')
    for label in ['parent100', 'whole250']:
        assert sha(static/f'{label}-recall.f64.npy') == static_receipt['files'][f'{label}-recall.f64.npy']
    parent = np.load(static/'parent100-recall.f64.npy')
    whole = np.load(static/'whole250-recall.f64.npy')
    policy = np.column_stack([values['target'][:, 0], parent[:, 1:]])
    np.save(folder/'target-fine15-policy-recall.f64.npy', policy)
    deltas, columns = [], []
    for control in ['exclusive_replay', 'random']:
        deltas.append(values['target']-values[control])
        columns.extend({'candidate': 'target_fine', 'control': control, 'budget': b} for b in [15, 250])
    deltas.append(policy-whole)
    columns.extend({'candidate': 'target_fine15_policy', 'control': 'whole250', 'budget': b} for b in BUDGETS)
    delta = np.concatenate(deltas, axis=1)
    assert delta.shape == (nq, 8)
    inference = analyze(name, key, delta, columns, 202610181710, folder)
    extra_count = int((target >= 0).sum())
    assert extra_count == int((random >= 0).sum()) == sr['extra_copies_per_arm']
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
              'means': {k: v.mean(0).tolist() for k, v in values.items()},
              'mean_coverage': {k: float(v.mean()) for k, v in coverages.items()},
              'covered_but_not_retrieved_mass': {k: (coverages[k][:, None]-v).mean(0).tolist() for k, v in values.items()},
              'policy_mean': policy.mean(0).tolist(), 'whole250_mean': whole.mean(0).tolist(),
              'inference': inference, 'windows': windows, 'projection_seconds_shared_two_arms': projection_seconds,
              'extra_reference_copies_per_arm': extra_count,
              'extra_coordinates_and_canonical_ID_payload_bytes_per_arm': extra_count*(d*4+4),
              'query_placements_unchanged': True, 'original_exclusive_scores_reproduced_exactly': True,
              'source_receipt_sha256': sha(source/'complete.json'), 'old_zoom_receipt_sha256': sha(old/'complete.json'),
              'static_receipt_sha256': sha(static/'complete.json'),
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
              'scope': 'Coverage versus within-view ranking loss. The latter mixes placement and crowding; '
                       'it is not a pure crowding estimate. One query view, up to two reference copies; global truth denominator unchanged.'}
    write(folder/'complete.json', result)
    return result


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'context-zoom-intent-v1.json')
    write(out/'intent.json', intent)
    records = []
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, name, d, str(out)) for name in intent['panels'] for d in [2, 3]]
        for future in as_completed(futures):
            r = future.result()
            records.append({'name': r['name'], 'dimension': r['dimension'],
                'receipt_sha256': sha(out/f"{r['name']}-{r['dimension']}d"/'complete.json')})
            write(out/'progress.json', {'status': 'context_comparisons', 'utc': now(), 'complete': len(records), 'total': 16})
            print({'complete': r['name'], 'dimension': r['dimension']}, flush=True)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
