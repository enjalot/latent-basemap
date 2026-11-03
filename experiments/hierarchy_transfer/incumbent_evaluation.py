"""Rescore all recipes on the shared training-disjoint reference intersection."""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from incumbent_helpers import checked, bind_files
from followup_stats import analyze
from score_math import map_recall, audit, BUDGETS


def load_bound(folder, filename):
    receipt = read(folder/'complete.json')
    checked(folder/filename, receipt['files'][filename])
    return np.load(folder/filename)


def fine_scores(key, positions, truth):
    zoom = H/'zoom-evaluation-v1'/key
    views = load_bound(zoom, 'per-view-raw.f32.npy')
    source = H/'zoom-neighbors-v1'/key
    receipt = read(source/'complete.json')
    checked(source/'route.u8.npy', receipt['route_sha256'])
    route = np.load(source/'route.u8.npy')
    off, indices, mass = truth
    nref, nq = len(positions), len(off)-1
    fine = np.empty((nq, 2))
    coverage = np.empty(nq)
    seen = np.zeros(nq, np.uint8)
    records = []
    for window in range(16):
        guard()
        selected = np.flatnonzero(route[positions] == window)
        queries = np.flatnonzero(route[262144:] == window)
        assert len(selected) > 250
        inverse = np.full(nref, -1, np.int32)
        inverse[selected] = np.arange(len(selected))
        ptr, local_ids, weights = [0], [], []
        for query in queries:
            lo, hi = off[query:query+2]
            local = inverse[indices[lo:hi]]
            keep = local >= 0
            local_ids.extend(local[keep].tolist())
            weights.extend(mass[lo:hi][keep].tolist())
            ptr.append(len(local_ids))
            coverage[query] = float(mass[lo:hi][keep].sum()/15)
        if len(queries):
            reference = views[positions[selected]]
            query_coordinates = views[262144+queries]
            local_truth = (np.asarray(ptr, np.int64), np.asarray(local_ids, np.int32), np.asarray(weights, np.float64))
            values, diagnostics = map_recall(reference, query_coordinates, *local_truth, workers=4, budgets=[15, 250])
            witness = audit(reference, query_coordinates, *local_truth, values, count=min(8, len(queries)), budgets=[15, 250])
            assert np.all(values <= coverage[queries, None]+1e-13)
            fine[queries] = values
            seen[queries] += 1
        else:
            diagnostics, witness = [], {'no_queries': True}
        records.append({'window': window, 'references': len(selected), 'queries': len(queries),
                        'ties': diagnostics, 'full_distance_witnesses': witness})
    assert np.all(seen == 1)
    return fine, coverage, {'windows': records, 'view_coordinates_sha256': sha(zoom/'per-view-raw.f32.npy'),
                            'route_sha256': sha(source/'route.u8.npy')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'openalex-incumbent-intent-v2.json')
    write(out/'intent.json', intent)
    for dirname in ['incumbent-native-v2', 'incumbent-conditional-v2', 'incumbent-local-v3']:
        bind_files(H/dirname)
    roles = H/'incumbent-roles-v2/openalex'
    rr = bind_files(roles, 'complete.json')
    nref, nq = rr['references'], rr['queries']
    truth = [load_bound(roles, filename) for filename in
             ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    positions = np.load(roles/'original-reference-positions.i32.npy')
    all_positions = np.r_[positions, 262144+np.arange(nq)]
    np.testing.assert_array_equal(np.load(roles/'query-family.npy'), np.load(H/'evaluation-panels-v1/openalex/query-family.npy'))
    records = []
    for dimension in [2, 3]:
        guard()
        key = f'openalex-{dimension}d'
        folder = out/key
        folder.mkdir()
        original_source = H/'source-search-v1/openalex'
        original_truth = [load_bound(original_source, filename) for filename in
                          ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
        replay, replay_coverage, _ = fine_scores(key, np.arange(262144, dtype=np.int32), original_truth)
        np.testing.assert_array_equal(replay, load_bound(H/'zoom-evaluation-v1'/key, 'fine-recall.f64.npy'))
        np.testing.assert_array_equal(replay_coverage, load_bound(H/'zoom-evaluation-v1'/key, 'source-route-coverage.f64.npy'))
        path = (H/'incumbent-local-v3/selected085-2d.f32.npy' if dimension == 2
                else H/'incumbent-conditional-v2/selected-3d.f32.npy')
        coordinates = np.load(path)
        assert coordinates.shape == (nref+nq, dimension) and np.isfinite(coordinates).all()
        scores, diagnostics = map_recall(coordinates[:nref], coordinates[nref:], *truth, workers=4)
        witness = audit(coordinates[:nref], coordinates[nref:], *truth, scores)
        np.save(folder/'retained-incumbent-recall.f64.npy', scores)
        static = H/'static-evaluation-v2'/key
        large = H/'large-evaluation-v1'/key
        inputs = [('small_whole250', static, 'whole250'), ('small_seam1', static, 'seam-1'),
                  ('small_parent100', static, 'parent100'), ('large_coarse200', large, 'coarse200'),
                  ('large_flat263restart', large, 'flat263-restart'), ('large_flat263long', large, 'flat263-long')]
        candidate_scores, checks, bindings = {}, {}, {}
        for label, origin, stem in inputs:
            guard()
            filename = f'{stem}-projected.f32.npy'
            points = load_bound(origin, filename)[all_positions]
            values, diag = map_recall(points[:nref], points[nref:], *truth, workers=4)
            checked_scores = audit(points[:nref], points[nref:], *truth, values)
            candidate_scores[label] = values
            checks[label] = {'ties': diag, 'full_distance_witnesses': checked_scores}
            bindings[str(origin/filename)] = sha(origin/filename)
            write(folder/'progress.json', {'status': 'recomputing_shared_population_scores', 'utc': now(), 'candidate': label})
        fine, coverage, fine_check = fine_scores(key, positions, truth)
        parent, coarse = candidate_scores['small_parent100'], candidate_scores['large_coarse200']
        candidate_scores.update(small_fine15=np.column_stack([fine[:, 0], parent[:, 1:]]),
                                large_three_levels=np.column_stack([fine[:, 0], parent[:, 1], coarse[:, 2:]]),
                                large_fine_coarse=np.column_stack([fine[:, 0], coarse[:, 1:]]),
                                large_medium_coarse=np.column_stack([parent[:, 0], coarse[:, 1:]]))
        np.save(folder/'source-route-coverage.f64.npy', coverage)
        deltas, columns, means = [], [], {}
        for label in intent['primary_candidates']:
            values = candidate_scores[label]
            assert values.shape == scores.shape == (nq, 4)
            np.save(folder/f'{label}-recall.f64.npy', values)
            means[label] = values.mean(0).tolist()
            deltas.append(values-scores)
            columns.extend({'candidate': label, 'control': 'retained_selected085' if dimension == 2 else 'retained_conditional10',
                            'budget': budget} for budget in BUDGETS)
        inference = analyze('openalex', key, np.concatenate(deltas, axis=1), columns, 202610181810, folder)
        record = {'status': 'complete', 'utc': now(), 'name': 'openalex', 'dimension': dimension,
                  'references': nref, 'queries': nq, 'incumbent_means': scores.mean(0).tolist(), 'candidate_means': means, **inference,
                  'incumbent_map_sha256': sha(path), 'candidate_coordinate_bindings': bindings,
                  'source_truth_and_role_receipt_sha256': sha(roles/'complete.json'), 'global_candidate_checks': checks,
                  'fine_view_checks': fine_check, 'mean_source_route_coverage': float(coverage.mean()),
                  'old_fine_scores_and_coverage_replay_bitexact': True,
                  'ties': diagnostics, 'full_distance_witnesses': witness,
                  'files': {p.name: sha(p) for p in folder.glob('*.npy')},
                  'comparison_scope': 'Absolutequalityagainstretained4Msupportrecipe; common217782training-disjointreferencepopulation '
                                      'andcurrent2048developmentqueries. Allsource truth andcandidate scores recomputed after filtering. '
                                      'Not equaltrainingcost; nofreshconfirmationclaim.'}
        write(folder/'complete.json', record)
        records.append({'dimension': dimension, 'receipt_sha256': sha(folder/'complete.json')})
        write(out/'progress.json', {'status': 'retained_incumbent_comparisons', 'utc': now(), 'completed': len(records), 'total': 2})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
