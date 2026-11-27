"""Independent completed mixture or local-duration transfer audit."""
import argparse
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from audit_validation_preparation import Audit, rows, close
from fresh_validation_report import cohort_summary

B4 = [15, 250, 2000, 16000]

def run(kind):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    stem = 'mixture-support' if kind == 'mixture' else 'long-local-transfer'
    evaluation, _ = a.stage(stem+'-evaluation-v1'); report, _ = a.stage(stem+'-report-v1')
    exports = {f: rows(report/f) for f in ['all-fixed-contrasts.csv', 'all-cohort-results.csv', 'cohort-macro-and-worst.csv', 'recipe-costs.csv']}
    family = 8 if kind == 'mixture' else 6; cases = []
    for root in sorted(evaluation.glob('*-?d')):
        guard(); r = a.receipt(root); name, d = r['name'], r['dimension']; key = root.name
        if kind == 'mixture':
            maps = {'mixed25': a.array(root, 'recall.f64.npy'),
                'uniform_whole250': a.array(H/'static-evaluation-v2'/key, 'whole250-recall.f64.npy'),
                'farthest_first': a.array(H/'representative-evaluation-v1'/key/'farthest_first', 'recall.f64.npy')}
            delta = np.column_stack([maps['mixed25']-maps['uniform_whole250'], maps['mixed25']-maps['farthest_first']])
        else:
            maps = {'mature_fine15': a.array(root, 'mature_fine15-recall.f64.npy'),
                'flat263_long': a.array(H/'large-evaluation-v1'/key, 'flat263-long-recall.f64.npy')}
            fine = a.array(root, 'local100-fine-recall.f64.npy'); oldfine = a.array(root, 'local33-fine-recall.f64.npy')
            old = H/'mature-transfer-evaluation-v1'/key
            np.testing.assert_array_equal(oldfine, a.array(old, 'fine-recall.f64.npy'))
            np.testing.assert_array_equal(a.array(root, 'source-route-coverage.f64.npy'), a.array(old, 'source-route-coverage.f64.npy'))
            np.testing.assert_array_equal(maps['mature_fine15'][:, 1:], a.array(old, 'mature_fine15-recall.f64.npy')[:, 1:])
            np.testing.assert_array_equal(maps['mature_fine15'][:, 0], fine[:, 0])
            delta = np.column_stack([fine-oldfine, maps['mature_fine15']-maps['flat263_long']])
        close(delta, a.array(root, 'query-delta.f64.npy'))
        contrasts = r['inference']['contrasts']; assert len(contrasts) == r['inference']['bootstrap']['family_size'] == family
        reps = a.array(root, 'paired-bootstrap-delta.f64.npy'); assert reps.shape == (20000, family)
        ci = np.quantile(reps, [.05/(2*family), 1-.05/(2*family)], axis=0).T
        for j, c in enumerate(contrasts):
            close(c['delta'], math.fsum(delta[:, j])/2048); close(c['conditional_family_adjusted95_interval'], ci[j])
        cohort = H/'cohorts-v1'/name; cr = a.receipt(cohort)
        a.bind(cohort/'labels.json', cr['files']['labels.json']); labels = read(cohort/'labels.json')
        labels['boundary'] = np.where(a.array(H/'static-evaluation-v2'/key, 'query-boundary.bool.npy'), 'boundary', 'interior').tolist()
        grouped = cohort_summary(labels, maps, delta)
        def index(row):
            return next(j for j, c in enumerate(contrasts) if all(str(c.get(f, '')) == row[f] for f in ['candidate', 'control', 'space', 'budget']))
        for row in exports['all-fixed-contrasts.csv']:
            if row['representation'] != name or int(row['dimension']) != d: continue
            j = index(row); close(float(row['delta_pp']), 100*math.fsum(delta[:, j])/2048)
            close([float(row['CI_low_pp']), float(row['CI_high_pp'])], 100*ci[j])
        for row in exports['all-cohort-results.csv']:
            if row['representation'] != name or int(row['dimension']) != d: continue
            j = index(row); mask = np.asarray(labels[row['axis']]) == row['group']; group = grouped[row['axis']]['groups'][row['group']]
            assert int(row['queries']) == int(mask.sum()) == group['queries']
            assert (row['eligible'] == 'True') == group['eligible'] == (mask.sum() >= 40)
            close(float(row['descriptive_delta_pp']), 100*math.fsum(delta[mask, j])/mask.sum())
        for row in exports['cohort-macro-and-worst.csv']:
            if row['representation'] != name or int(row['dimension']) != d: continue
            j = index(row); g = grouped[row['axis']]; eligible = [v['delta_means'][j] for v in g['groups'].values() if v['eligible']]
            assert len(eligible) == int(row['eligible_groups']) and len(g['unassessable_groups']) == int(row['unassessable_groups'])
            if eligible:
                close(float(row['descriptive_macro_pp']), 100*math.fsum(eligible)/len(eligible))
                close(float(row['descriptive_worst_pp']), 100*min(eligible))
        cases.append({'name': name, 'dimension': d, 'query_loss_fractions': np.mean(delta < -1e-13, axis=0).tolist(),
            'query_gain_fractions': np.mean(delta > 1e-13, axis=0).tolist(),
            'contrast_count': family, 'mean_differences': delta.mean(0).tolist(),
            'nonmonotone_policy_query_fraction': float(np.mean(np.any(np.diff(maps['mature_fine15'], axis=1) < -1e-13, axis=1))) if kind != 'mixture' else None})
    for row in exports['recipe-costs.csv']:
        key = f"{row['representation']}-{row['dimension']}d"; d = int(row['dimension']); arm = row['arm']
        if kind == 'mixture':
            if arm == 'uniform_whole250':
                fr = a.receipt(H/'parent-maps-v2'/key); nodes = [fr['parent'], fr['whole_continuation']]
            else:
                fr = a.receipt(H/'mixture-support-maps-v1'/key if arm == 'mixed25' else H/'representative-maps-v1'/key/arm)
                nodes = list(fr['fits'].values())
            assert len(nodes) == 2 and sum(v['row_epochs'] for v in nodes) == 250*65536
            levels, support = 1, 65536
        else:
            large = a.receipt(H/'large-maps-v1'/key)
            if arm == 'flat263_long': nodes = [large['fits']['flat263long']]; levels, support = 1, 262144
            else:
                stage_name, allocation = ('long-local-transfer-maps-v1', 'parent200_local100') if arm == 'local100' else ('mature-transfer-maps-v1', 'parent200_local33')
                local = a.receipt(H/stage_name/key/allocation)
                nodes = [large['fits']['coarse200']]+[v['fit'] for v in local['fits']]; levels, support = 2, 262144+16*24576
            assert int(row['fit_nodes_counted_once']) == len(nodes)
        assert int(float(row['training_row_epochs'])) == sum(v['row_epochs'] for v in nodes)
        assert int(row['CSR_schedule_checks']) == sum(v['directed_edges_after_pruning']*v['epochs'] for v in nodes)
        close(float(row['sum_recorded_fit_call_seconds']), math.fsum(v['seconds'] for v in nodes))
        assert int(row['support_coordinate_bytes']) == support*d*4
        field = 'reference_coordinate_bytes' if kind == 'mixture' else 'reference_coordinate_route_bytes'
        assert int(row[field]) == 262144*(levels*d*4+(levels == 2))
    extra = {}
    if kind == 'mixture':
        coverage = rows(report/'coverage-comparisons.csv')
        for row in coverage:
            r = a.receipt(H/'mixture-support-source-v1'/row['representation'])
            expected = r['coverage'][row['arm']][row['population']]
            assert int(row['rows']) == expected['rows']; close(float(row['mean_distance']), expected['mean'])
            close([float(row['quantile_'+q]) for q in ['0', '10', '25', '50', '75', '90', '100']], expected['quantiles'])
        extra['bound_coverage_rows'] = len(coverage)
    else:
        common = rows(report/'all-eight-spaces-versus-flat263-original-families.csv')
        for row in common:
            old = row['evidence_role'] == 'earlier_core_development'
            stage_name = 'hierarchy-duration-evaluation-v1' if old else 'long-local-transfer-evaluation-v1'
            r = a.receipt(H/stage_name/f"{row['representation']}-{row['dimension']}d")
            assert int(row['original_family_size']) == r['inference']['bootstrap']['family_size'] == (18 if old else 6)
            match = next(c for c in r['inference']['contrasts'] if c.get('candidate') == ('parent200_local100' if old else 'mature_fine15')
                and c.get('control') == 'flat263_long' and c['budget'] == int(row['budget']))
            close(float(row['delta_pp']), 100*match['delta'])
            close([float(row['CI_low_pp']), float(row['CI_high_pp'])], np.asarray(match['conditional_family_adjusted95_interval'])*100)
        extra['original_family_comparison_rows'] = len(common)
    assert len(cases) == (16 if kind == 'mixture' else 8)
    write(out/'case-diagnostics.json', cases); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'kind': kind, 'seconds': time.monotonic()-tick,
        'cases': len(cases), 'rows_audited': {k: len(v) for k, v in exports.items()}, **extra,
        'bindings_sha256': sha(out/'bindings.json'), 'verified_bindings': len(a.bindings),
        'case_diagnostics_sha256': sha(out/'case-diagnostics.json'), 'fresh_roles_closed': True,
        'scope': 'Independent saved-score/interval/cohort andactual-nodework audit. Bound source qualifications retained; no new placement orsearch.'})

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--kind', choices=['mixture', 'long_local'], required=True)
    with threadpool_limits(limits=2): run(p.parse_args().kind)
