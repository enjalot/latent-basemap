"""Shared qualification and sparse-view scoring for the larger fine hierarchy."""
import os
import time
import numpy as np
from common import H, read, sha
from score_math import map_recall, audit

ALLOCATIONS = ['parent100_local100', 'parent200_local33']


def bound(root, filename, receipt=None):
    receipt = read(root/'complete.json') if receipt is None else receipt
    assert sha(root/filename) == receipt['files'][filename]
    return np.load(root/filename)


def timing_gate(seconds, remaining_work_units, workers, reserve_seconds):
    deadline = read(H/'contract.json')['deadline_timestamp']
    available = float(os.environ['TRANSFER_DEADLINE'])-time.time()
    estimated = 1.5*seconds*remaining_work_units/workers
    assert estimated+60 < available, 'first-case estimate exceeds this stage deadline'
    assert estimated+reserve_seconds < deadline-time.time(), 'reserve downstream work before original cutoff'
    return {'first_case_seconds': seconds, 'remaining_relative_work_units': remaining_work_units,
            'workers': workers, 'slowdown_factor': 1.5, 'estimated_remaining_seconds': estimated,
            'stage_seconds_available': available, 'downstream_seconds_reserved': reserve_seconds,
            'campaign_seconds_available': deadline-time.time()}


def route_majority(owner, neighbors):
    labels = owner[neighbors[:, :15]]
    counts = np.column_stack([(labels == w).sum(1) for w in range(16)])
    route = np.argmax(counts, axis=1).astype(np.uint8)
    for q in np.unique(np.linspace(0, len(route)-1, min(64, len(route))).astype(int)):
        expected = sorted(range(16), key=lambda w: (-int(np.sum(labels[q] == w)), w))[0]
        assert route[q] == expected
    return route, counts.max(1)/15


def placement_check(coordinates, nn, cosine):
    from projection import project, wrapper_single
    if not len(nn):
        return np.empty(0, np.int32), np.empty((0, coordinates.shape[1]), np.float32), {'no_inputs': True}
    chosen = np.unique(np.r_[np.arange(min(4, len(nn))), np.arange(max(0, len(nn)-4), len(nn))])
    parallel = project(coordinates, nn[chosen], cosine[chosen], batch=4, parallel=True)
    serial = project(coordinates, nn[chosen], cosine[chosen], batch=3, parallel=False)
    np.testing.assert_array_equal(parallel, serial)
    np.testing.assert_array_equal(parallel[:1], wrapper_single(coordinates, nn[chosen[:1]], cosine[chosen[:1]]))
    return chosen, parallel, {'rows': chosen.tolist(), 'serial_batch3_parallel_batch4_bit_exact': True,
                              'public_single_query_bit_exact': True, 'fixed_training_rows': len(coordinates)}


def view_scores(refids, points, qids, queries, ip, ids, mass, global_references=262144):
    assert len(refids) == len(points) == len(np.unique(refids))
    assert len(qids) == len(queries) > 0
    inverse = np.full(global_references, -1, np.int32)
    inverse[refids] = np.arange(len(refids))
    offsets, selected, weights, coverage = [0], [], [], []
    for q in qids:
        lo, hi = ip[q:q+2]
        mapped = inverse[ids[lo:hi]]
        keep = mapped >= 0
        selected.append(mapped[keep]); weights.append(mass[lo:hi][keep])
        offsets.append(offsets[-1]+int(keep.sum()))
        coverage.append(float(mass[lo:hi][keep].sum()/15))
    coverage = np.asarray(coverage)
    if not len(refids):
        values = np.zeros((len(qids), 2))
        np.testing.assert_array_equal(coverage, 0)
        return values, coverage, {'empty_view_all_truth_missed': True}
    offsets = np.asarray(offsets, np.int64)
    selected, weights = np.concatenate(selected), np.concatenate(weights)
    budgets = [min(15, len(refids)), min(250, len(refids))]
    values, ties = map_recall(points, queries, offsets, selected, weights, workers=2, budgets=budgets)
    witness = audit(points, queries, offsets, selected, weights, values,
                    count=min(8, len(qids)), budgets=budgets)
    assert np.all(values <= coverage[:, None]+1e-13)
    return values, coverage, {'effective_budgets': budgets, 'requested_budgets': [15, 250],
                              'ties': ties, 'full_distance_witnesses': witness}


def fixture():
    rng = np.random.default_rng(202610182131)
    points = rng.normal(size=(32, 2))
    queries = rng.normal(size=(3, 2))
    truth = np.asarray([np.arange(i, i+15) % 32 for i in [0, 9, 20]], np.int32)
    ip = np.arange(0, 46, 15, dtype=np.int64)
    mass = np.ones(45)
    cases = []
    for tied in [False, True]:
        coordinates = np.zeros_like(points) if tied else points
        qcoords = np.zeros_like(queries) if tied else queries
        for count in [0, 3, 17, 32]:
            refids = np.arange(count, dtype=np.int32)
            got, cov, _ = view_scores(refids, coordinates[refids], np.arange(3), qcoords,
                                      ip, truth.ravel(), mass, global_references=32)
            for q in range(3):
                for j, budget in enumerate([15, 250]):
                    expected = 0.
                    if count:
                        distance = np.linalg.norm(coordinates[refids]-qcoords[q], axis=1)
                        b = min(budget, count)
                        cut = sorted(float(x) for x in distance)[b-1]
                        eps = 8*np.finfo(float).eps*max(1, cut)
                        below = sum(x <= cut-eps for x in distance) if cut-eps >= 0 else 0
                        border = sum(x <= cut+eps for x in distance)-below
                        credit = (b-below)/border
                        expected = sum(1. if distance[i] <= cut-eps else credit if distance[i] <= cut+eps else 0.
                                       for i in truth[q] if i < count)/15
                    assert abs(expected-got[q, j]) < 1e-13
            cases.append({'references': count, 'all_coordinate_ties': tied, 'scalar_query_budget_checks': 6})
    owner = np.arange(64) % 16
    nn = rng.integers(64, size=(32, 30))
    route_majority(owner, nn)
    return {'status': 'passed', 'sparse_and_tied_view_cases': cases, 'scalar_router_witnesses': 32}
