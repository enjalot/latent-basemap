"""Independent full-distance witnesses and scalar export checks for rank competition."""
import argparse
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, sha, write
from audit_validation_preparation import Audit, rows, close


def scalar_oracle(reference, query, route, ptr, ids, mass, budgets, positions):
    """Full sort and scalar weighted sums; no spatial tree or report functions."""
    reference, query = np.asarray(reference, np.float64), np.asarray(query, np.float64)
    n = len(reference); output = np.zeros((len(positions), len(budgets), 7)); coverage = []
    for i, q in enumerate(positions):
        distances = np.sqrt(np.sum((reference-query[q])**2, axis=1))
        own = route[:n] == route[n+q]; ordered = np.sort(distances); own_ordered = np.sort(distances[own])
        lo, hi = ptr[q:q+2]; neighbors = ids[lo:hi]; weights = mass[lo:hi]
        cov = math.fsum(float(w) for k, w in zip(neighbors, weights) if own[k])/15; coverage.append(cov)
        for j, budget in enumerate(budgets):
            def credits(sorted_distances, allowed, count):
                if not count: return np.zeros(n)
                cut = float(sorted_distances[count-1]); epsilon = 8*np.finfo(float).eps*max(1, cut)
                lower = allowed & (distances <= cut-epsilon) if cut-epsilon >= 0 else np.zeros(n, bool)
                upper = allowed & (distances <= cut+epsilon)
                weight = (count-int(lower.sum()))/(int(upper.sum())-int(lower.sum()))
                return np.where(lower, 1., np.where(upper, weight, 0.))
            global_credit = credits(ordered, np.ones(n, bool), budget)
            owner_credit = credits(own_ordered, own, min(budget, len(own_ordered)))
            gh = math.fsum(float(w)*float(global_credit[k]) for k, w in zip(neighbors, weights) if own[k])/15
            oh = math.fsum(float(w)*float(global_credit[k]) for k, w in zip(neighbors, weights) if not own[k])/15
            restricted = math.fsum(float(w)*float(owner_credit[k]) for k, w in zip(neighbors, weights))/15
            foreign = math.fsum(float(x) for x in global_credit[~own])/budget
            output[i, j] = [gh, oh, restricted, restricted-gh, cov-restricted, 1-cov-oh, foreign]
    return output, np.asarray(coverage)


def fixtures():
    from static_blend_competition import decompose
    rng = np.random.default_rng(202610190450); cases = []
    for dimension in [2, 3]:
        for layout in ['random', 'all_ties', 'mixed_ties', 'near_ties']:
            reference = rng.normal(size=(64, dimension)); queries = rng.normal(size=(8, dimension))
            if layout == 'all_ties': reference[:] = 0; queries[:] = 0
            elif layout == 'mixed_ties': reference[:32] = 0; queries[:4] = 0
            elif layout == 'near_ties': reference = 1+np.arange(64)[:, None]*1e-16*np.ones((1, dimension)); queries[:] = 0
            for ownership in ['mixed_with_empty_query_owner', 'single_owner']:
                route = np.r_[np.arange(64) % 4, [0, 1, 2, 3, 4, 0, 1, 2]]
                if ownership == 'single_owner': route[:] = 0
                neighbors = np.array([rng.choice(64, 20, replace=False) for _ in range(8)], np.int32)
                ptr = np.arange(0, 161, 20); weights = np.full(160, .75); budgets = [1, 4, 15, 32, 64]
                actual, cov = decompose(reference, queries, route, ptr, neighbors.ravel(), weights, budgets)
                expected, covered = scalar_oracle(reference, queries, route, ptr, neighbors.ravel(), weights, budgets, range(8))
                np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0); close(cov, covered)
                cases.append({'dimension': dimension, 'layout': layout, 'ownership': ownership,
                              'scalar_component_cells': actual.size, 'max_error': float(abs(actual-expected).max())})
    return {'status': 'passed', 'cases': cases, 'scalar_component_cells': sum(c['scalar_component_cells'] for c in cases)}


def run(stage):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    root, summary = a.stage(stage); a.bind(root/'bindings.json', summary['bindings_sha256'])
    for p, digest in read(root/'bindings.json').items(): a.bind(p, digest)
    write(out/'fixtures.json', fixtures())
    intent = read(root/'intent.json'); a.bind(root/'intent.json')
    fields, budgets, arms = intent['fields'], intent['budgets'], intent['arms']
    records = summary['records']; checked, cells, scalar_rows = [], 0, 0
    case_rows, cohort_rows = rows(root/'all-case-components.csv'), rows(root/'all-cohort-components.csv')
    contrast_rows, contrast_groups = rows(root/'all-case-contrasts.csv'), rows(root/'all-cohort-contrasts.csv')
    arrays, labels_cache = {}, {}
    for entry in records:
        guard(); folder = Path(entry['folder']); a.bind(folder/'complete.json', entry['receipt_sha256']); rec = a.receipt(folder)
        name, dimension, arm = rec['name'], rec['dimension'], rec['arm']; case = f'{name}-{dimension}d'
        assert rec['fields'] == fields and rec['budgets'] == budgets
        def get(field):
            desc = rec['descriptors'][field]; a.bind(desc['path'], desc['sha256']); return np.load(desc['path'], mmap_mode='r')
        points, route, old = get('coordinates'), get('route'), get('scores')
        truth = [a.array(H/'source-search-v1'/name, f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
        ptr, ids, mass = truth
        assert np.all(np.diff(ptr) >= 15) and np.all((mass > 0) & (mass <= 1))
        close(np.add.reduceat(mass, ptr[:-1]), np.full(2048, 15.))
        covered = np.add.reduceat(mass*(route[ids] == np.repeat(route[262144:], np.diff(ptr))), ptr[:-1])/15
        values, coverage = a.array(folder, 'components.f64.npy'), a.array(folder, 'coverage.f64.npy')
        close(coverage, covered); close(values[:, :, :2].sum(2), old)
        close(values[:, :, 3], values[:, :, 2]-values[:, :, 0])
        close(values[:, :, 4], coverage[:, None]-values[:, :, 2]); close(values[:, :, 5], 1-coverage[:, None]-values[:, :, 1])
        close(values[:, :, [0, 1, 3, 4, 5]].sum(2), np.ones((2048, 4)))
        assert np.all(values >= -2e-12) and np.all(values <= 1+2e-12)
        positions = np.asarray(intent['full_distance_witness_positions'])
        expected, witness_cov = scalar_oracle(points[:262144], points[262144:], route, *truth, budgets, positions)
        close(values[positions], expected); close(coverage[positions], witness_cov); cells += expected.size
        if case not in labels_cache:
            cr = H/'cohorts-v1'/name; receipt = a.receipt(cr); a.bind(cr/'labels.json', receipt['files']['labels.json'])
            labels = read(cr/'labels.json'); labels['boundary'] = np.where(a.array(H/'static-evaluation-v2'/case, 'query-boundary.bool.npy'), 'boundary', 'interior').tolist()
            labels_cache[case] = labels
        labels = labels_cache[case]
        matches = lambda r: r['representation'] == name and int(r['dimension']) == dimension and r['arm'] == arm
        selected = [(r, np.ones(2048, bool)) for r in case_rows if matches(r)]
        groups = [r for r in cohort_rows if matches(r)]
        assert len(selected) == len(budgets) and len(groups) == len(budgets)*sum(len(set(v)) for v in labels.values())
        for row in groups:
            mask = np.asarray(labels[row['axis']]) == row['group']; assert (row['eligible'] == 'True') == (mask.sum() >= 40)
            selected.append((row, mask))
        for row, mask in selected:
            j, count = budgets.index(int(row['budget'])), int(mask.sum()); assert int(row['queries']) == count
            for k, field in enumerate(fields): close(float(row[field+'_percent']), 100*math.fsum(values[mask, j, k])/count)
            close(float(row['global_hit_percent']), 100*math.fsum(values[mask, j, 0]+values[mask, j, 1])/count)
            close(float(row['owner_source15_coverage_percent']), 100*math.fsum(coverage[mask])/count)
            close(float(row['queries_with_own_displacement_percent']), 100*np.count_nonzero(values[mask, j, 3] > 1e-13)/count)
        scalar_rows += len(selected); arrays[(name, dimension, arm)] = values
        checked.append({'case': case, 'arm': arm, 'witness_queries': len(positions), 'scalar_component_cells': expected.size,
                        'max_full_distance_error': float(abs(values[positions]-expected).max())})
    for row in contrast_rows+contrast_groups:
        name, dimension = row['representation'], int(row['dimension']); labels = labels_cache[f'{name}-{dimension}d']
        mask = np.ones(2048, bool) if 'axis' not in row else np.asarray(labels[row['axis']]) == row['group']
        n, j = int(mask.sum()), budgets.index(int(row['budget'])); assert n == int(row['queries'])
        if 'axis' in row: assert (row['eligible'] == 'True') == (n >= 40)
        c, control = arrays[(name, dimension, row['candidate'])], arrays[(name, dimension, row['control'])]
        delta = c[mask, j]-control[mask, j]
        numbers = [math.fsum(delta[:, k])/n for k in range(7)]
        for field, val in [('global_delta_pp', numbers[0]+numbers[1]), ('own_restricted_contribution_pp', numbers[2]),
                           ('foreign_displacement_contribution_pp', -numbers[3]), ('other_truth_contribution_pp', numbers[1]),
                           ('foreign_candidate_fraction_delta_pp', numbers[6])]: close(float(row[field]), 100*val)
        close(numbers[0]+numbers[1], numbers[2]-numbers[3]+numbers[1])
    assert len(checked) == 96 and len(case_rows) == 384 and len(contrast_rows) == 512
    expected_groups = 4*sum(sum(len(set(v)) for v in labels.values()) for labels in labels_cache.values())
    assert len(cohort_rows) == 6*expected_groups and len(contrast_groups) == 8*expected_groups
    write(out/'checks.json', checked); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'map_cases': len(checked), 'full_distance_component_cells': cells, 'component_export_rows': scalar_rows,
        'contrast_export_rows': len(contrast_rows)+len(contrast_groups), 'verified_bindings': len(a.bindings),
        'bindings_sha256': sha(out/'bindings.json'), 'checks_sha256': sha(out/'checks.json'),
        'fresh_roles_closed': True, 'scope': 'Full-distance witnesses and all scalar component/cohort/contrast exports. Descriptive ownership counterfactual; no inference or new recipe.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', required=True)
    with threadpool_limits(limits=2): run(parser.parse_args().stage)
