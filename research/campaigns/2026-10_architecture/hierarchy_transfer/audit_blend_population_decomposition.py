"""Independent full-distance witnesses and scalar checks for population decomposition."""
import argparse
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, sha, write
from audit_validation_preparation import Audit, rows, close


def oracle(reference, queries, truth, budgets, positions):
    reference, queries = np.asarray(reference, np.float64), np.asarray(queries, np.float64)
    ptr, ids, mass = truth; result = []
    for q in positions:
        distance = np.sqrt(np.sum((reference-queries[q])**2, axis=1)); ordered = np.sort(distance); one = []
        lo, hi = ptr[q:q+2]
        for b in budgets:
            cut = float(ordered[b-1]); eps = 8*np.finfo(float).eps*max(1, cut)
            below = int(np.count_nonzero(distance <= cut-eps)) if cut-eps >= 0 else 0
            total = int(np.count_nonzero(distance <= cut+eps)); border = (b-below)/(total-below)
            one.append(math.fsum(float(w)*(1. if distance[i] <= cut-eps else border if distance[i] <= cut+eps else 0.)
                for i, w in zip(ids[lo:hi], mass[lo:hi]))/15)
        result.append(one)
    return np.asarray(result)


def fixtures():
    from blend_population_decomposition import components
    from score_math import map_recall
    rng = np.random.default_rng(202610190522); records = []
    for dimension in [2, 3]:
        for layout in ['random', 'all_ties', 'mixed_ties']:
            for mass_kind in ['unit', 'fractional']:
                p = rng.normal(size=(128, dimension)); q = rng.normal(size=(8, dimension))
                if layout == 'all_ties': p[:] = 0; q[:] = 0
                if layout == 'mixed_ties': p[:96] = 0; q[:4] = 0
                k = 15 if mass_kind == 'unit' else 20; ptr = np.arange(9)*k; weights = np.full(8*k, 15/k)
                old = (ptr, np.concatenate([rng.choice(64, k, replace=False) for _ in q]), weights)
                new = (ptr, np.concatenate([rng.choice(128, k, replace=False) for _ in q]), weights)
                budgets = [1, 15, 40, 64]
                a, _ = map_recall(p[:64], q, *old, workers=2, budgets=budgets)
                b, _ = map_recall(p, q, *old, workers=2, budgets=budgets)
                c, _ = map_recall(p, q, *new, workers=2, budgets=budgets)
                z = components(a, b, c); error = 0.
                for j, (rr, truth) in enumerate([(p[:64], old), (p, old), (p, new)]):
                    expected = oracle(rr, q, truth, budgets, range(8)); close(z[:, :, j], expected)
                    error = max(error, float(abs(z[:, :, j]-expected).max()))
                close(z[..., 3], b-a); close(z[..., 4], c-b); close(z[..., 5], c-a)
                records.append({'dimension': dimension, 'layout': layout, 'mass_kind': mass_kind,
                    'oracle_score_cells': a.size*3, 'max_error': error})
    return {'status': 'passed', 'cases': records, 'oracle_score_cells': sum(r['oracle_score_cells'] for r in records),
            'fixed_truth_expansion_monotone': True, 'algebra_checks': 'Two telescoping components sum to the observed population change.'}


def run(stage):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit(); root, s = a.stage(stage)
    a.bind(root/'bindings.json', s['bindings_sha256'])
    for p, digest in read(root/'bindings.json').items(): a.bind(p, digest)
    a.bind(root/'intent.json'); intent = read(root/'intent.json'); fields = intent['fields']; budgets = intent['budgets']
    positions = intent['full_distance_witness_positions']; assert positions == np.linspace(0, 2047, 32).astype(int).tolist()
    checked, cache, labels, cells, maxerror = [], {}, {}, 0, 0.
    for entry in s['records']:
        guard(); p = Path(entry['folder']); a.bind(p/'complete.json', entry['receipt_sha256']); r = a.receipt(p)
        name, d, arm = r['name'], r['dimension'], r['arm']; case = f'{name}-{d}d'
        def get(desc):
            a.bind(desc['path'], desc['sha256']); return np.load(desc['path'], mmap_mode='r')
        points = get(r['wide_descriptors']['coordinates']); route = get(r['wide_descriptors']['route'])
        oldpoints = get(r['old_descriptors']['coordinates']); oldroute = get(r['old_descriptors']['route'])
        before = get(r['old_descriptors']['scores']); after = get(r['wide_descriptors']['scores'])[:, :4]
        np.testing.assert_array_equal(points[:262144], oldpoints[:262144]); np.testing.assert_array_equal(points[1048576:], oldpoints[262144:])
        np.testing.assert_array_equal(route[:262144], oldroute[:262144]); np.testing.assert_array_equal(route[1048576:], oldroute[262144:])
        truths = [[a.array(H/source/name, f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
                  for source in ['source-search-v1', 'wide-source-v2']]
        values = a.array(p, 'components.f64.npy'); assert values.shape == (2048, 4, 6)
        np.testing.assert_array_equal(values[..., 0], before); np.testing.assert_array_equal(values[..., 2], after)
        close(values[..., 3], values[..., 1]-before); close(values[..., 4], after-values[..., 1]); close(values[..., 5], after-before)
        close(values[..., 3]+values[..., 4], values[..., 5]); assert np.max(values[..., 3]) <= 2e-13
        for j, truth in [(1, truths[0]), (2, truths[1])]:
            expected = oracle(points[:1048576], points[1048576:], truth, budgets, positions)
            close(values[positions, :, j], expected); cells += expected.size
            maxerror = max(maxerror, float(abs(values[positions, :, j]-expected).max()))
        cache[(name, d, arm)] = values
        if case not in labels:
            croot = H/'cohorts-v1'/name; cr = a.receipt(croot); a.bind(croot/'labels.json', cr['files']['labels.json'])
            axes = read(croot/'labels.json'); axes['boundary'] = np.where(a.array(H/'static-evaluation-v2'/case, 'query-boundary.bool.npy'), 'boundary', 'interior').tolist()
            labels[case] = axes
        checked.append({'name': name, 'dimension': d, 'arm': arm, 'oracle_cells': len(positions)*len(budgets)*2})
    scalar_cells = 0
    for filename, effects in [('all-case-components.csv', False), ('all-cohort-components.csv', False),
            ('all-case-effect-components.csv', True), ('all-cohort-effect-components.csv', True)]:
        for row in rows(root/filename):
            name, d, b = row['representation'], int(row['dimension']), int(row['budget']); j = budgets.index(b)
            v = cache[(name, d, row['candidate'])]-cache[(name, d, row['control'])] if effects else cache[(name, d, row['arm'])]
            mask = np.ones(2048, bool) if 'axis' not in row else np.asarray(labels[f'{name}-{d}d'][row['axis']]) == row['group']
            n = int(mask.sum()); assert n == int(row['queries'])
            if 'eligible' in row: assert (row['eligible'] == 'True') == (n >= 40)
            for k, field in enumerate(fields):
                close(float(row[field+'_pp']), 100*math.fsum(v[mask, j, k])/n); scalar_cells += 1
    # Verify all truth descriptors independently, including duplicate/tie mass.
    truth_checks = {}
    for name in intent['panels']:
        truth = [[a.array(H/source/name, f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
                 for source in ['source-search-v1', 'wide-source-v2']]
        for d in [2, 3]:
            case = f'{name}-{d}d'; route = a.array(H/'hierarchy-wide-extension-evaluation-v2'/case/'fine263long', 'route.u8.npy')
            saved = np.load(root/case/'truth-descriptors.f64.npy'); vals = []
            for q in range(2048):
                pairs = []
                for ptr, ids, mass in truth:
                    lo, hi = ptr[q:q+2]; assert abs(math.fsum(mass[lo:hi])-15) < 2e-11
                    pairs.append([(int(i), float(w)) for i, w in zip(ids[lo:hi], mass[lo:hi])])
                old, new = pairs; owner = route[1048576+q]
                vals.append([math.fsum(w for i, w in old if route[i] == owner)/15,
                    math.fsum(w for i, w in new if route[i] == owner)/15,
                    math.fsum(w for i, w in new if i < 262144)/15,
                    math.fsum(min(w, ww) for i, w in old for ii, ww in new if i == ii)/15])
            close(saved, vals); truth_checks[(name, d)] = np.asarray(vals)
    for row in rows(root/'truth-population-descriptors.csv'):
        name, d = row['representation'], int(row['dimension']); v = truth_checks[(name, d)]
        mask = np.ones(2048, bool) if row['axis'] == 'all' else np.asarray(labels[f'{name}-{d}d'][row['axis']]) == row['group']
        assert int(mask.sum()) == int(row['queries'])
        for j, field in enumerate(intent['truth_fields']): close(float(row[field+'_percent']), 100*math.fsum(v[mask, j])/int(mask.sum())); scalar_cells += 1
    assert len(checked) == 48 and cells == 12288
    write(out/'case-checks.json', checked); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'source_stage': stage, 'source_summary_sha256': sha(root/'summary.json'), 'map_cases': len(checked),
        'independent_full_distance_score_cells': cells, 'maximum_oracle_error': maxerror,
        'scalar_export_cells': scalar_cells, 'truth_descriptor_cells': 8*2048*4,
        'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'),
        'files': {'case-checks.json': sha(out/'case-checks.json')}, 'fresh_roles_closed': True,
        'scope': 'Independent geometry, fixed-truth monotonicity, telescoping algebra and scalar exports; descriptive only.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', required=True)
    with threadpool_limits(limits=2): run(parser.parse_args().stage)
