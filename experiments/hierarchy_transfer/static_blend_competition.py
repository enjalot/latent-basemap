"""Descriptive ownership/rank decomposition of completed static blend maps."""
import argparse
import math
import os
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, sha, write
from audit_validation_preparation import Audit
from route_loss_decomposition import axes
from report_metric import export
from scaled_math import timing_gate

BUDGETS = [15, 250, 2000, 16000]
ARMS = ['flat263_long', 'flat413_long', 'local_fraction0.25',
        'local_fraction0.5', 'local_fraction0.75', 'local_fraction1']
FIELDS = ['own_global_hit', 'other_global_hit', 'own_restricted_hit',
          'own_displacement', 'own_rank_miss', 'other_miss',
          'foreign_candidate_fraction']


def boundaries(tree, queries, budgets):
    radius, _ = tree.query(queries, k=budgets, workers=2)
    tolerance = 8*np.finfo(np.float64).eps*np.maximum(1, radius)
    inner, outer = radius-tolerance, radius+tolerance
    below, total = [], []
    for j in range(len(budgets)):
        lower = tree.query_ball_point(queries, np.maximum(inner[:, j], 0),
                                      return_length=True, workers=2)
        lower[inner[:, j] < 0] = 0
        below.append(lower)
        total.append(tree.query_ball_point(queries, outer[:, j], return_length=True, workers=2))
    below, total = np.column_stack(below), np.column_stack(total)
    # Tree distance arithmetic can round differently from NumPy at an almost
    # tied radius. Detect a wider ambiguous band, then use the same explicit
    # Euclidean distances as the independent full-distance specification.
    ambiguous = np.zeros(len(queries), bool)
    for j in range(len(budgets)):
        low = radius[:, j]-2*tolerance[:, j]
        lower = tree.query_ball_point(queries, np.maximum(low, 0), return_length=True, workers=2)
        lower[low < 0] = 0
        upper = tree.query_ball_point(queries, radius[:, j]+2*tolerance[:, j], return_length=True, workers=2)
        ambiguous |= upper-lower > 1
    for q in np.flatnonzero(ambiguous):
        distances = np.linalg.norm(tree.data-queries[q], axis=1)
        cuts = np.partition(distances, np.asarray(budgets)-1)[np.asarray(budgets)-1]
        epsilon = 8*np.finfo(np.float64).eps*np.maximum(1, cuts)
        inner[q], outer[q] = cuts-epsilon, cuts+epsilon
        for j in range(len(budgets)):
            below[q, j] = np.count_nonzero(distances <= inner[q, j]) if inner[q, j] >= 0 else 0
            total[q, j] = np.count_nonzero(distances <= outer[q, j])
    assert np.all(below <= budgets) and np.all(total >= budgets) and np.all(total > below)
    weight = (np.asarray(budgets)-below)/(total-below)
    return inner, outer, weight, ambiguous


def credit(distance, inner, outer, weight):
    return np.where(distance[:, None] <= inner, 1.,
                    np.where(distance[:, None] <= outer, weight, 0.))


def decompose(reference, query, route, ptr, ids, mass, budgets=BUDGETS):
    reference, query = np.asarray(reference, np.float64), np.asarray(query, np.float64)
    n, nq = len(reference), len(query)
    assert len(route) == n+nq and len(ptr) == nq+1 and ptr[-1] == len(ids) == len(mass)
    assert all(0 < b <= n for b in budgets) and np.isfinite(reference).all() and np.isfinite(query).all()
    tree = cKDTree(reference)
    inner, outer, weight, ambiguous = boundaries(tree, query, budgets)
    result = np.zeros((nq, len(budgets), len(FIELDS)), np.float64)
    coverage = np.zeros(nq)
    distances, same = [], []
    for q in range(nq):
        lo, hi = ptr[q:q+2]
        assert abs(math.fsum(mass[lo:hi])-15) < 2e-11
        selected = ids[lo:hi]
        assert len(selected) == len(np.unique(selected)) and np.all((selected >= 0) & (selected < n))
        dist = np.linalg.norm(reference[selected]-query[q], axis=1)
        own = route[selected] == route[n+q]
        weighted = mass[lo:hi, None]*credit(dist, inner[q], outer[q], weight[q])/15
        result[q, :, 0], result[q, :, 1] = weighted[own].sum(0), weighted[~own].sum(0)
        coverage[q] = math.fsum(mass[lo:hi][own])/15
        distances.append(dist); same.append(own)
    for owner in np.unique(route[n:]):
        rr, qq = np.flatnonzero(route[:n] == owner), np.flatnonzero(route[n:] == owner)
        if not len(rr):
            result[qq, :, 6] = 1.
            continue
        own_tree = cKDTree(reference[rr])
        effective = [min(b, len(rr)) for b in budgets]
        oi, oo, ow, _ = boundaries(own_tree, query[qq], effective)
        for i, q in enumerate(qq):
            lo, hi = ptr[q:q+2]; own = same[q]
            result[q, :, 2] = (mass[lo:hi][own, None]*
                credit(distances[q][own], oi[i], oo[i], ow[i])).sum(0)/15
        # Expected owner occupancy of the *global* tied candidate set. This is
        # a count of retrieved points, distinct from weighted source15 credit.
        for j, budget in enumerate(budgets):
            below = own_tree.query_ball_point(query[qq], np.maximum(inner[qq, j], 0),
                                               return_length=True, workers=2)
            below[inner[qq, j] < 0] = 0
            total = own_tree.query_ball_point(query[qq], outer[qq, j], return_length=True, workers=2)
            for i in np.flatnonzero(ambiguous[qq]):
                distance = np.linalg.norm(reference[rr]-query[qq[i]], axis=1)
                below[i] = np.count_nonzero(distance <= inner[qq[i], j]) if inner[qq[i], j] >= 0 else 0
                total[i] = np.count_nonzero(distance <= outer[qq[i], j])
            selected_own = below+(total-below)*weight[qq, j]
            result[qq, j, 6] = 1-selected_own/budget
    result[:, :, 3] = result[:, :, 2]-result[:, :, 0]
    result[:, :, 4] = coverage[:, None]-result[:, :, 2]
    result[:, :, 5] = 1-coverage[:, None]-result[:, :, 1]
    assert result.min() >= -2e-12 and result.max() <= 1+2e-12
    np.testing.assert_allclose(result[:, :, [0, 1, 3, 4, 5]].sum(2), 1, atol=2e-12, rtol=0)
    assert np.all(np.diff(result[:, :, :3], axis=1) >= -2e-12)
    return result, coverage


def inputs(a, name, dimension, arm):
    case = f'{name}-{dimension}d'
    backbone, blend = H/'backbone-hierarchy-evaluation-v1'/case, H/'backbone-static-blend-evaluation-v1'/case
    if arm == 'flat263_long':
        root, filename = H/'large-evaluation-v1'/case, 'flat263-long-projected.f32.npy'
    elif arm == 'flat413_long':
        root, filename = backbone, 'flat413-long-projected.f32.npy'
    else:
        root, filename = blend, arm+'-projected.f32.npy'
    points = a.array(root, filename)
    route = a.array(backbone, 'route.u8.npy')
    scores = a.array(blend, arm+'-recall.f64.npy')
    truth = [a.array(H/'source-search-v1'/name, f) for f in
             ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    descriptors = {'coordinates': {'path': str(root/filename), 'sha256': a.bind(root/filename)},
                   'route': {'path': str(backbone/'route.u8.npy'), 'sha256': a.bind(backbone/'route.u8.npy')},
                   'scores': {'path': str(blend/(arm+'-recall.f64.npy')), 'sha256': a.bind(blend/(arm+'-recall.f64.npy'))}}
    assert points.shape == (264192, dimension) and scores.shape == (2048, 4)
    return points, route, scores, truth, descriptors


def summary_fields(values, coverage, mask, j):
    chosen = values[mask, j]; n = int(mask.sum())
    return {'queries': n, 'owner_source15_coverage_percent': 100*float(coverage[mask].mean()),
            **{field+'_percent': 100*float(chosen[:, k].mean()) for k, field in enumerate(FIELDS)},
            'global_hit_percent': 100*float(chosen[:, :2].sum(1).mean()),
            'queries_with_own_displacement_percent': 100*float(np.mean(chosen[:, 3] > 1e-13))}


def contrast_fields(candidate, control, mask, j):
    delta = candidate[mask, j]-control[mask, j]
    return {'queries': int(mask.sum()),
            'global_delta_pp': 100*float(delta[:, :2].sum(1).mean()),
            'own_restricted_contribution_pp': 100*float(delta[:, 2].mean()),
            'foreign_displacement_contribution_pp': -100*float(delta[:, 3].mean()),
            'other_truth_contribution_pp': 100*float(delta[:, 1].mean()),
            'foreign_candidate_fraction_delta_pp': 100*float(delta[:, 6].mean())}


def bytes_guard():
    guard()
    size = sum(p.stat().st_blocks*512 for root in H.glob('static-blend-competition-*') if root.is_dir()
               for p in root.rglob('*') if p.is_file())
    assert size < .25*2**30, 'competition diagnostic disk cap'
    return size


def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    a.bind(H/intent_name); intent = read(H/intent_name); write(out/'intent.json', intent)
    assert intent['status'] == 'registered_post_result_descriptive_diagnostic'
    assert intent['arms'] == ARMS and intent['budgets'] == BUDGETS and intent['fields'] == FIELDS
    for descriptor in intent['dependencies']:
        a.stage(descriptor['stage']); a.bind(H/descriptor['stage']/'summary.json', descriptor['summary_sha256'])
    records, case_rows, cohort_rows, contrasts, cohort_contrasts = [], [], [], [], []
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]
    for number, (name, dimension) in enumerate(cases):
        start = time.monotonic(); case = f'{name}-{dimension}d'; arrays = {}
        labels = axes(a, name, dimension)
        masks = [(None, None, np.ones(2048, bool))]+[(axis, str(group), np.asarray(v) == group)
            for axis, v in labels.items() for group in np.unique(v)]
        for arm in ARMS:
            bytes_guard(); points, route, old, truth, descriptors = inputs(a, name, dimension, arm)
            values, coverage = decompose(points[:262144], points[262144:], route, *truth)
            np.testing.assert_allclose(values[:, :, :2].sum(2), old, atol=2e-13, rtol=0)
            folder = out/case/arm; folder.mkdir(parents=True)
            np.save(folder/'components.f64.npy', values); np.save(folder/'coverage.f64.npy', coverage)
            write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'name': name,
                'dimension': dimension, 'arm': arm, 'budgets': BUDGETS, 'fields': FIELDS,
                'descriptors': descriptors, 'old_global_scores_max_error': float(abs(values[:, :, :2].sum(2)-old).max()),
                'files': {p.name: sha(p) for p in folder.glob('*.npy')}})
            records.append({'folder': str(folder), 'receipt_sha256': sha(folder/'complete.json')}); arrays[arm] = values
            for axis, group, mask in masks:
                for j, budget in enumerate(BUDGETS):
                    row = {'representation': name, 'dimension': dimension, 'arm': arm, 'budget': budget,
                           **summary_fields(values, coverage, mask, j)}
                    if axis is None: case_rows.append(row)
                    else: cohort_rows.append({**row, 'axis': axis, 'group': group, 'eligible': int(mask.sum()) >= 40})
        for candidate in ARMS[2:]:
            for control in ARMS[:2]:
                for axis, group, mask in masks:
                    for j, budget in enumerate(BUDGETS):
                        row = {'representation': name, 'dimension': dimension, 'candidate': candidate,
                               'control': control, 'budget': budget,
                               **contrast_fields(arrays[candidate], arrays[control], mask, j)}
                        if axis is None: contrasts.append(row)
                        else: cohort_contrasts.append({**row, 'axis': axis, 'group': group, 'eligible': int(mask.sum()) >= 40})
        if number == 0:
            gate = timing_gate(time.monotonic()-start, sum(d/2 for _, d in cases[1:]), 1, 14400)
            write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
        write(out/'progress.json', {'status': 'competition_decomposition', 'utc': now(), 'complete': number+1, 'total': len(cases)})
    assert len(records) == 96 and len(case_rows) == 384 and len(contrasts) == 512
    for filename, data in [('all-case-components.csv', case_rows), ('all-cohort-components.csv', cohort_rows),
                           ('all-case-contrasts.csv', contrasts), ('all-cohort-contrasts.csv', cohort_contrasts)]:
        export(out/filename, data)
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'map_cases': len(records), 'case_rows': len(case_rows), 'cohort_rows': len(cohort_rows),
        'contrasts': len(contrasts), 'cohort_contrasts': len(cohort_contrasts), 'records': records,
        'fields': FIELDS, 'first_case_timing_gate': gate, 'verified_bindings': len(a.bindings),
        'bindings_sha256': sha(out/'bindings.json'), 'files': {p.name: sha(p) for p in out.glob('*.csv')},
        'artifact_bytes': bytes_guard(), 'fresh_roles_closed': True, 'scope': intent['interpretation_limits']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--intent-name', required=True)
    with threadpool_limits(limits=2): run(parser.parse_args().intent_name)
