"""Independent weighted-route mass and scalar-export audit of lost recall."""
import argparse
import csv
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from audit_validation_preparation import Audit, close, rows


def run(stage):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    root, summary = a.stage(stage)
    a.bind(root/'bindings.json', summary['bindings_sha256'])
    for p, digest in read(root/'bindings.json').items(): a.bind(p, digest)
    case_rows, group_rows = rows(root/'all-case-components.csv'), rows(root/'all-cohort-components.csv')
    checked, groups_checked, zero_coverage, cases = 0, 0, 0, []
    for entry in summary['records']:
        guard(); folder = Path(entry['folder']); a.bind(folder/'complete.json', entry['receipt_sha256']); r = a.receipt(folder)
        n, name, d, label, population = r['references'], r['representation'], r['dimension'], r['recipe'], r['population']
        rd, fd = r['route_descriptor'], r['fine_score_descriptor']
        a.bind(rd['path'], rd['sha256']); a.bind(fd['path'], fd['sha256'])
        route, fine = np.load(rd['path'], mmap_mode='r'), np.load(fd['path'], mmap_mode='r')
        truth = H/('source-search-v1' if n == 262144 else 'wide-source-v2')/name
        assert n in [262144, 1048576]
        a.bind(truth/'complete.json', r['source_truth_receipt_sha256'])
        ptr, ids, weight = [a.array(truth, f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
        counts = np.diff(ptr); assert (counts >= 15).all()
        query_route = np.repeat(route[n:], counts)
        # Different aggregation from the report's scalar query loop.
        inside = (route[ids] == query_route)*weight
        coverage = np.add.reduceat(inside, ptr[:-1])/15
        np.testing.assert_allclose(np.add.reduceat(weight, ptr[:-1]), 15, atol=2e-11, rtol=0)
        close(coverage, a.array(folder, 'coverage.f64.npy'))
        components = a.array(folder, 'components.f64.npy')
        np.testing.assert_array_equal(components[:, :, 0], fine)
        close(components[:, :, 1], coverage[:, None]-fine)
        close(components[:, :, 2], np.broadcast_to(1-coverage[:, None], fine.shape))
        assert np.all(components >= -1e-13); close(components.sum(2), np.ones(fine.shape))
        cohorts = H/'cohorts-v1'/name; cr = a.receipt(cohorts); a.bind(cohorts/'labels.json', cr['files']['labels.json'])
        labels = read(cohorts/'labels.json')
        labels['boundary'] = np.where(a.array(H/'static-evaluation-v2'/f'{name}-{d}d', 'query-boundary.bool.npy'), 'boundary', 'interior').tolist()
        matches = lambda x: x['population'] == population and x['representation'] == name and int(x['dimension']) == d and x['recipe'] == label
        selected = [(row, np.ones(2048, bool)) for row in case_rows if matches(row)]
        group_selected = [row for row in group_rows if matches(row)]
        assert len(selected) == 2 and len(group_selected) == 2*sum(len(set(v)) for v in labels.values())
        seen = set()
        for row in group_selected:
            ident = (int(row['budget']), row['axis'], row['group']); assert ident not in seen; seen.add(ident)
            mask = np.asarray(labels[row['axis']]) == row['group']; assert (row['eligible'] == 'True') == (mask.sum() >= 40)
            assert row['eligibility'] == ('assessable_descriptive' if mask.sum() >= 40 else 'unassessable_small_group')
            selected.append((row, mask))
        for row, mask in selected:
            j = [15, 250].index(int(row['budget'])); count = int(mask.sum()); assert int(row['queries']) == count
            hit, cover = fine[mask, j], coverage[mask]
            inside_miss, outside_miss = cover-hit, 1-cover
            for column, values in [('hit_percent', hit), ('within_view_missed_percent', inside_miss), ('outside_view_missed_percent', outside_miss), ('coverage_percent', cover)]:
                close(float(row[column]), 100*math.fsum(values)/count)
            positive = cover > 1e-13; mass = math.fsum(cover)
            assert int(row['queries_with_zero_coverage']) == int((~positive).sum())
            for field, calculated in [
                ('conditional_recall_of_covered_mass_percent', 100*math.fsum(hit)/mass if mass > 1e-13 else None),
                ('mean_query_conditional_recall_percent', 100*math.fsum(hit[positive]/cover[positive])/int(positive.sum()) if positive.any() else None)]:
                if calculated is None: assert row[field] == ''
                else: close(float(row[field]), calculated)
            for field, condition in [('outside_dominated_query_percent', outside_miss > inside_miss+1e-13),
                ('within_dominated_query_percent', inside_miss > outside_miss+1e-13),
                ('tied_miss_components_query_percent', abs(outside_miss-inside_miss) <= 1e-13)]:
                close(float(row[field]), 100*np.count_nonzero(condition)/count)
            outside_mean, inside_mean = math.fsum(outside_miss)/count, math.fsum(inside_miss)/count
            expected = 'outside_view' if outside_mean > inside_mean+1e-13 else 'within_view' if inside_mean > outside_mean+1e-13 else 'tie'
            assert row['larger_mean_miss_component'] == expected
        checked += 2; groups_checked += len(group_selected); zero_coverage += int((coverage <= 1e-13).sum())
        cases.append({'population': population, 'representation': name, 'dimension': d, 'recipe': label,
            'maximum_sum_identity_error': float(abs(components.sum(2)-1).max()), 'zero_coverage_queries': int((coverage <= 1e-13).sum())})
    assert len(cases) == summary['map_cases'] == 40 and checked == len(case_rows) == 80
    assert groups_checked == len(group_rows) == summary['cohort_rows']
    write(out/'checks.json', cases); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'map_cases': len(cases), 'case_rows': checked, 'cohort_rows': groups_checked, 'zero_coverage_queries': zero_coverage,
        'population_specific_route_mass_independently_recomputed': True, 'all_components_and_exported_scalar_statistics_verified': True,
        'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'), 'checks_sha256': sha(out/'checks.json'),
        'fresh_roles_closed': True, 'new_inference_or_recipe_selection': False,
        'scope': 'Audit of a descriptive identity. No mechanism causality, significance, new source search or new quality test.'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--stage', required=True)
    with threadpool_limits(limits=2): run(p.parse_args().stage)
