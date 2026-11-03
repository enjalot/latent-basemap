"""Independent whole-study factorial, cohort, endpoint and fit-cost audit."""
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from audit_validation_preparation import Audit, close, rows
from fresh_validation_report import cohort_summary

ARMS = ['raw', 'scale_only', 'rigid_only', 'full']
COEFFICIENTS = {'scale_without_rigid': [-1, 1, 0, 0], 'scale_with_rigid': [0, 0, -1, 1],
    'rigid_without_scale': [-1, 0, 1, 0], 'rigid_with_scale': [0, -1, 0, 1], 'scale_by_rigid_interaction': [1, -1, -1, 1]}


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    root, summary = a.stage('placement-frame-evaluation-v1'); report, rs = a.stage('placement-frame-report-v1')
    exported = {f: rows(report/f) for f in ['all-fixed-contrasts.csv', 'all-cohort-results.csv', 'cohort-macro-and-worst.csv']}
    costs, alignments = rows(report/'frame-costs.csv'), rows(report/'alignment-scales.csv')
    counted = {f: 0 for f in exported}; records = []
    for case in summary['cases']:
        guard(); name, d = case['name'], case['dimension']; k = f'{name}-{d}d'; folder = root/k
        a.bind(folder/'complete.json', case['receipt_sha256']); r = a.receipt(folder)
        columns = r['inference']['contrasts']; assert len(columns) == r['inference']['bootstrap']['family_size'] == 30
        scores = {space+'/'+arm: a.array(folder, arm+suffix) for space, suffix in [('global', '-recall.f64.npy'), ('exclusive_fine', '-fine-recall.f64.npy')] for arm in ARMS}
        delta = np.empty((2048, 30))
        for j, column in enumerate(columns):
            budgets = [15, 250, 2000, 16000] if column['space'] == 'global' else [15, 250]
            v = [scores[column['space']+'/'+arm][:, budgets.index(column['budget'])] for arm in ARMS]
            weights = COEFFICIENTS[column['contrast']]
            delta[:, j] = sum(w*x for w, x in zip(weights, v))
            close(math.fsum(delta[:, j])/2048, column['delta'])
        close(delta, a.array(folder, 'query-delta.f64.npy'))
        bootstrap = a.array(folder, 'paired-bootstrap-delta.f64.npy'); assert bootstrap.shape == (20000, 30)
        intervals = np.quantile(bootstrap, [.05/60, 1-.05/60], axis=0).T
        for j, column in enumerate(columns): close(intervals[j], column['conditional_family_adjusted95_interval'])
        for arm, old in [('raw', 'D_raw_sorted_then_align'), ('full', 'C_local_aligned')]:
            for space, suffix in [('global', '-recall.f64.npy'), ('exclusive_fine', '-fine-recall.f64.npy')]:
                np.testing.assert_array_equal(scores[space+'/'+arm], a.array(H/'placement-mechanism-v1'/k, old+suffix))
        cohort = H/'cohorts-v1'/name; cr = a.receipt(cohort); a.bind(cohort/'labels.json', cr['files']['labels.json'])
        labels = read(cohort/'labels.json')
        labels['boundary'] = np.where(a.array(H/'static-evaluation-v2'/k, 'query-boundary.bool.npy'), 'boundary', 'interior').tolist()
        grouped = cohort_summary(labels, scores, delta)
        signatures = [(c['contrast'], c['space'], c['budget']) for c in columns]; assert len(set(signatures)) == 30
        for filename, lines in exported.items():
            selected = [x for x in lines if x['representation'] == name and int(x['dimension']) == d]; seen = set()
            for row in selected:
                j = signatures.index((row['contrast'], row['space'], int(row['budget'])))
                identity = (j, row.get('axis'), row.get('group')); assert identity not in seen; seen.add(identity)
                if filename == 'all-fixed-contrasts.csv':
                    close(float(row['delta_pp']), 100*math.fsum(delta[:, j])/2048)
                    close([float(row['CI_low_pp']), float(row['CI_high_pp'])], intervals[j]*100)
                elif filename == 'all-cohort-results.csv':
                    mask = np.asarray(labels[row['axis']]) == row['group']; assert int(row['queries']) == int(mask.sum())
                    assert (row['eligible'] == 'True') == (mask.sum() >= 40)
                    close(float(row['descriptive_delta_pp']), 100*math.fsum(delta[mask, j])/int(mask.sum()))
                else:
                    groups = grouped[row['axis']]; eligible = [g['delta_means'][j] for g in groups['groups'].values() if g['eligible']]
                    assert len(eligible) == int(row['eligible_groups']) and len(groups['unassessable_groups']) == int(row['unassessable_groups'])
                    if eligible:
                        close(float(row['descriptive_macro_pp']), 100*math.fsum(eligible)/len(eligible))
                        close(float(row['descriptive_worst_pp']), 100*min(eligible))
            expected = 30 if filename == 'all-fixed-contrasts.csv' else 30*sum(len(set(x)) for x in labels.values()) if filename == 'all-cohort-results.csv' else 30*len(labels)
            assert len(selected) == expected; counted[filename] += len(selected)
        parent, local = a.receipt(H/'parent-maps-v2'/k), a.receipt(H/'local-maps-v2'/k)
        nodes = [parent['parent']]+[f['fit'] for f in local['fits']]
        work = sum(f['rows']*f['epochs'] for f in nodes); assert work == sum(f['row_epochs'] for f in nodes) == 250*65536
        seconds = math.fsum(f['seconds'] for f in nodes)
        original_cost = a.receipt(H/'policy-costs-placement-v1'/k)
        selected_costs = [c for c in costs if c['representation'] == name and int(c['dimension']) == d]
        assert {c['cell'] for c in selected_costs} == set(ARMS) and len(selected_costs) == 4
        for row in selected_costs:
            arm = row['cell']; assert int(row['training_row_epochs']) == work and int(row['new_fits']) == 0
            close(float(row['sum_recorded_fit_call_seconds']), seconds)
            assert int(row['support_coordinate_bytes']) == 16*6144*d*4
            assert int(row['static_coordinate_bytes_per_million']) == 1000000*d*4
            assert int(row['fine_view_coordinate_and_route_bytes_per_million']) == 1000000*(d*4+1)
            if arm in ['scale_only', 'rigid_only']:
                times = r['new_placement_times'][arm]; projection, delivery = times['projection'], times['delivery_transform']
                close(float(row['incremental_experiment_placement_and_delivery_seconds']), projection+delivery)
            else:
                old = original_cost['policies']['D_raw_sorted_then_align' if arm == 'raw' else 'C_local_aligned']
                projection, delivery = old['intrinsic_panel_projection_seconds_if_identified'], old.get('post_placement_alignment_and_qualification_seconds', 0.)
                assert float(row['incremental_experiment_placement_and_delivery_seconds']) == 0
            if projection is None: assert row['intrinsic_projection_seconds_shared_host'] == ''
            else: close(float(row['intrinsic_projection_seconds_shared_host']), projection)
            if delivery is None: assert row['delivery_transform_and_qualification_seconds'] == ''
            else: close(float(row['delivery_transform_and_qualification_seconds']), delivery)
        scales = []
        for window, fitted in zip(r['windows'], local['fits']):
            assert window['alignment'] == fitted['alignment']
            assert all(v['original_delivered_points_bitexact'] for v in window['endpoint_replays'].values())
            assert all(v['production_canary_bitexact'] for v in window['new_arms'].values())
            scales.append(fitted['alignment']['scale'])
        selected_scales = [x for x in alignments if x['representation'] == name and int(x['dimension']) == d]
        assert len(selected_scales) == 5
        for row in selected_scales: close(float(row['training_fitted_alignment_scale']), np.quantile(scales, float(row['quantile'])))
        records.append({'name': name, 'dimension': d, 'row_epochs': work,
            'query_loss_fraction_by_contrast': np.mean(delta < -1e-13, axis=0).tolist(),
            'original_endpoints_bitexact': True, 'all16_training_alignments_and_placement_witnesses_verified': True})
    assert len(records) == 16 and counted == {f: len(v) for f, v in exported.items()}
    assert len(costs) == 64 and len(alignments) == 80
    write(out/'case-diagnostics.json', records); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'cases': 16, 'rows_audited': counted, 'cost_rows': 64, 'alignment_descriptor_rows': 80,
        'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'),
        'case_diagnostics_sha256': sha(out/'case-diagnostics.json'), 'fresh_roles_closed': True,
        'scope': 'Independent original-family arithmetic, allcohort coverage, exact endpoints, actualfitnodes and recorded placement costs. Frame interventions still include coordinate-dependent initialization/RNG and FP32 rounding; this audit does not claim pure scale causality or rigid invariance.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
