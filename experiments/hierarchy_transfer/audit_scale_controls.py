"""Independent whole-study audit of support, duration and stronger-parent tests."""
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
from report_metric import export

B4 = [15, 250, 2000, 16000]
FIELDS = ['candidate', 'control', 'space', 'truth', 'contrast', 'budget', 'old_budget']
STAGES = {
    'factorial': ('support-dose-factorial-evaluation-v1', 'policy-comparisons-factorial-v1', 20, 16),
    'million': ('million-support-evaluation-v2', 'million-support-report-v2', 18, 8),
    'backbone': ('backbone-hierarchy-evaluation-v1', 'backbone-hierarchy-report-v1', 11, 16),
    'scaled_wide': ('scaled-wide-evaluation-v2', 'policy-comparisons-scaled-wide-v2', 25, 8),
    'wide_extension': ('hierarchy-wide-extension-evaluation-v2', 'hierarchy-wide-extension-report-v1', 20, 8),
    'static_blend': ('backbone-static-blend-evaluation-v1', 'backbone-static-blend-report-v1', 32, 16),
    'wide_static_blend': ('backbone-wide-blend-evaluation-v1', 'backbone-wide-blend-report-v1', 56, 8),
}
CORE = ['monet-clip512', 'monet-dino1536', 'openalex', 'jina-fineweb']


def scores_and_deltas(a, folder, kind, contrasts):
    if kind == 'factorial':
        maps = {label: a.array(folder, label+'-recall.f64.npy')
                for label in ['small200', 'small800', 'large200', 'large800']}
        s0, s1, l0, l1 = [maps[k] for k in ['small200', 'small800', 'large200', 'large800']]
        effects = {'dose_effect_small': s1-s0, 'dose_effect_large': l1-l0,
            'support_effect_200': l0-s0, 'support_effect_800': l1-s1,
            'support_by_dose_interaction': (l1-s1)-(l0-s0)}
        delta = np.column_stack([effects[c['contrast']][:, B4.index(c['budget'])] for c in contrasts])
    elif kind == 'million':
        budgets = {'current1M': B4+[64000], 'prefix262K': B4}
        maps = {pop+'/'+label: a.array(folder, pop+'-'+label+'-recall.f64.npy')
            for pop in budgets for label in ['million200', 'large200', 'large800']}
        delta = np.column_stack([maps[c['truth']+'/'+c['candidate']][:, budgets[c['truth']].index(c['budget'])]
            - maps[c['truth']+'/'+c['control']][:, budgets[c['truth']].index(c['budget'])] for c in contrasts])
    elif kind == 'scaled_wide':
        maps = {label: a.array(folder, label+'-recall.f64.npy') for label in
            ['parent100_local100', 'parent200_local33', 'flat250_restart', 'flat263_long', 'parent100', 'parent200']}
        for label, parent in [('parent100_local100', 'parent100'), ('parent200_local33', 'parent200')]:
            np.testing.assert_array_equal(maps[label][:, 1:], maps[parent][:, 1:])
            np.testing.assert_array_equal(maps[label][:, 0], a.array(folder/label, 'fine-recall.f64.npy')[:, 0])
        delta = np.column_stack([maps[c['candidate']][:, (B4+[64000]).index(c['budget'])]
            - maps[c['control']][:, (B4+[64000]).index(c['budget'])] for c in contrasts])
    elif kind == 'wide_extension':
        maps = {label: a.array(folder, label+'-recall.f64.npy') for label in
            ['fine200short', 'fine200long', 'fine263long', 'parent200', 'flat263_long', 'flat413_long', 'long_local_fine15', 'backbone_fine15']}
        for policy, fine, parent in [('long_local_fine15', 'fine200long', 'parent200'), ('backbone_fine15', 'fine263long', 'flat263_long')]:
            np.testing.assert_array_equal(maps[policy][:, 0], maps[fine][:, 0])
            np.testing.assert_array_equal(maps[policy][:, 1:], maps[parent][:, 1:])
        delta = np.column_stack([maps[c['candidate']][:, (B4+[64000]).index(c['budget'])]
            - maps[c['control']][:, (B4+[64000]).index(c['budget'])] for c in contrasts])
    elif kind in ['static_blend', 'wide_static_blend']:
        labels = sorted({c[k] for c in contrasts for k in ['candidate', 'control']})
        maps = {label: a.array(folder, label+'-recall.f64.npy') for label in labels}
        budgets = B4+[64000] if kind == 'wide_static_blend' else B4
        if kind == 'wide_static_blend':
            narrow = {label: a.array(H/'backbone-static-blend-evaluation-v1'/folder.name, label+'-recall.f64.npy') for label in labels}
        values = []
        for c in contrasts:
            j = budgets.index(c['budget']); value = maps[c['candidate']][:, j]-maps[c['control']][:, j]
            if c.get('contrast') == 'reference_expansion_interaction':
                assert kind == 'wide_static_blend' and c['truth'] == 'population_specific_source15' and c['old_budget'] == c['budget']
                # Independent grouping: candidate's population change minus control's.
                value = (maps[c['candidate']][:, j]-narrow[c['candidate']][:, j])-(maps[c['control']][:, j]-narrow[c['control']][:, j])
            values.append(value)
        delta = np.column_stack(values)
    else:
        maps = {label: a.array(folder, label+'-recall.f64.npy')
            for label in ['fine200', 'fine263', 'flat263_long', 'flat413_long', 'backbone_fine15']}
        np.testing.assert_array_equal(maps['backbone_fine15'][:, 0], maps['fine263'][:, 0])
        np.testing.assert_array_equal(maps['backbone_fine15'][:, 1:], maps['flat263_long'][:, 1:])
        delta = np.column_stack([maps[c['candidate']][:, B4.index(c['budget'])]
            - maps[c['control']][:, B4.index(c['budget'])] for c in contrasts])
    return maps, delta


def costs(a, name, d, kind):
    case = f'{name}-{d}d'; large = a.receipt(H/'large-maps-v1'/case)
    if kind == 'factorial':
        fit = a.receipt(H/'support-dose-factorial-maps-v1'/case)
        dose = a.receipt(H/'dose-maps-v1'/case)
        arms = {'small200': [fit['fits']['small200']['fit']], 'small800': [dose['fits']['small800']],
                'large200': [large['fits']['coarse200']], 'large800': [fit['fits']['large800']['fit']]}
    elif kind == 'million':
        fit = a.receipt(H/'million-support-maps-v2'/case)
        factorial = a.receipt(H/'support-dose-factorial-maps-v1'/case)
        arms = {'million200': [fit['fit']], 'large200': [large['fits']['coarse200']],
                'large800': [factorial['fits']['large800']['fit']]}
    elif kind == 'scaled_wide':
        parent = a.receipt(H/'scaled-parents-v1'/case)
        p100, p200 = parent['parent100_fit'], parent['parent200_reused_fit']
        arms = {label: [p]+[x['fit'] for x in a.receipt(H/'scaled-local-maps-v1'/case/label)['fits']]
            for label, p in [('parent100_local100', p100), ('parent200_local33', p200)]}
        arms.update(parent100=[p100], parent200=[p200],
            flat250_restart=[p100, parent['flat_continuation150_fit']], flat263_long=[large['fits']['flat263long']])
    elif kind == 'wide_extension':
        short = a.receipt(H/'scaled-local-maps-v1'/case/'parent200_local33')
        long = a.receipt(H/'hierarchy-duration-maps-v1'/case/'parent200_local100')
        backbone = a.receipt(H/'backbone-hierarchy-maps-v1'/case/'parent263_local100')
        flat = a.receipt(H/'backbone-hierarchy-flat-v1'/case)
        arms = {'mature_fine15': [large['fits']['coarse200']]+[x['fit'] for x in short['fits']],
            'long_local_fine15': [large['fits']['coarse200']]+[x['fit'] for x in long['fits']],
            'backbone_fine15': [large['fits']['flat263long']]+[x['fit'] for x in backbone['fits']],
            'flat263_long': [large['fits']['flat263long']], 'flat413_long': [flat['fit']]}
    else:
        local = a.receipt(H/'backbone-hierarchy-maps-v1'/case/'parent263_local100')
        oldstage = 'hierarchy-duration-maps-v1' if name in CORE else 'long-local-transfer-maps-v1'
        old = a.receipt(H/oldstage/case/'parent200_local100')
        flat = a.receipt(H/'backbone-hierarchy-flat-v1'/case)
        arms = {'backbone_fine15': [large['fits']['flat263long']]+[x['fit'] for x in local['fits']],
            'flat413_long': [flat['fit']], 'flat263_long': [large['fits']['flat263long']],
            'parent200_local100': [large['fits']['coarse200']]+[x['fit'] for x in old['fits']]}
    if kind in ['static_blend', 'wide_static_blend']:
        blended_nodes = arms.pop('backbone_fine15'); arms.pop('parent200_local100')
        for fraction in [.25, .5, .75, 1.]: arms['local_fraction'+format(fraction, 'g')] = blended_nodes
    output = []
    for label, nodes in arms.items():
        levels = (2 if label in ['parent100_local100', 'parent200_local33'] else 1) if kind == 'scaled_wide' else (1 if len(nodes) == 1 else 2)
        support_rows = (262144+16*24576 if levels == 2 else 262144) if kind == 'scaled_wide' else sum(x['rows'] for x in nodes)
        count = 1048576 if kind in ['million', 'scaled_wide', 'wide_extension', 'wide_static_blend'] else 262144
        output.append({'representation': name, 'dimension': d, 'arm': label,
            'fit_nodes_counted_once': len(nodes), 'training_row_epochs': sum(x['rows']*x['epochs'] for x in nodes),
            'CSR_schedule_checks': sum(x['directed_edges_after_pruning']*x['epochs'] for x in nodes),
            'sum_recorded_fit_call_seconds': math.fsum(x['seconds'] for x in nodes),
            'support_coordinate_bytes': support_rows*d*4,
            'reference_coordinate_route_bytes': count*d*4 if kind in ['static_blend', 'wide_static_blend'] else count*(levels*d*4+(levels == 2)),
            'scope': 'Recovered actual fit-node work and payload only. Shared graph/search preparation and projection costs remain separately bound; fit-call sums are not end-to-end wall time.'})
        assert all(x['row_epochs'] == x['rows']*x['epochs'] for x in nodes)
    lookup = {r['arm']: r for r in output}
    if kind == 'factorial': assert lookup['small800']['training_row_epochs'] == lookup['large200']['training_row_epochs'] == 52428800
    if kind == 'million': assert lookup['million200']['training_row_epochs'] == lookup['large800']['training_row_epochs'] == 209715200
    if kind == 'backbone': assert lookup['backbone_fine15']['training_row_epochs'] == lookup['flat413_long']['training_row_epochs'] == 108265472
    if kind in ['static_blend', 'wide_static_blend']:
        assert all(x['training_row_epochs'] == 108265472 for x in output if x['arm'] != 'flat263_long')
    if kind == 'wide_extension':
        assert lookup['backbone_fine15']['training_row_epochs'] == lookup['flat413_long']['training_row_epochs'] == 108265472
        assert lookup['mature_fine15']['training_row_epochs'] == 65404928 and lookup['long_local_fine15']['training_row_epochs'] == 91750400
    return output


def geometry(a, folder):
    r = a.receipt(folder); case = folder.name
    points = a.array(folder, 'per-view-raw.f32.npy')
    parent = a.array(H/'large-evaluation-v1'/case, 'flat263-long-projected.f32.npy')
    training = a.array(H/'backbone-hierarchy-parents-v1'/case, 'parent263.f32.npy').astype(np.float64)
    centered = training-training.mean(0)
    radius = np.sqrt(np.mean(np.einsum('ij,ij->i', centered, centered)))
    close(radius, r['geometry_transition']['parent_RMS_radius'])
    routes = a.array(folder, 'route.u8.npy')
    local = a.receipt(H/'backbone-hierarchy-maps-v1'/case/'parent263_local100')
    distances = np.empty(len(points)); seen = np.zeros(len(points), np.uint8)
    for w, fit in enumerate(local['fits']):
        select = np.flatnonzero(routes == w); t = fit['alignment']
        rotation = np.asarray(t['rotation']); offset = np.asarray(t['offset'])
        moved = np.einsum('ij,jk->ik', points[select].astype(np.float64), rotation)*t['scale']+offset
        differences = moved-parent[select]
        distances[select] = np.sqrt(np.einsum('ij,ij->i', differences, differences))/radius
        seen[select] += 1
    np.testing.assert_array_equal(seen, np.ones_like(seen))
    for role, selected in [('reference', distances[:262144]), ('query', distances[262144:])]:
        close(selected, a.array(folder, role+'-transition-shift.f64.npy'))
        close(np.quantile(selected, [0, .1, .5, .9, .95, 1]), r['geometry_transition'][role+'_shift_quantiles'])
    return {'all_reference_and_query_shifts_recomputed': True, 'rows': len(points), 'training_only_alignment': True}


def blend_geometry(a, folder, wide=False):
    """Reassemble saved coordinates with separate per-axis arithmetic."""
    case = folder.name; r = a.receipt(folder)
    parent = a.array(H/('wide-evaluation-v2' if wide else 'large-evaluation-v1')/case,
        'large_flat263long-projected.f32.npy' if wide else 'flat263-long-projected.f32.npy')
    old = H/'hierarchy-wide-extension-evaluation-v2'/case/'fine263long' if wide else H/'backbone-hierarchy-evaluation-v1'/case
    count = 1048576 if wide else 262144
    raw, route = a.array(old, 'per-view-raw.f32.npy'), a.array(old, 'route.u8.npy')
    fits = a.receipt(H/'backbone-hierarchy-maps-v1'/case/'parent263_local100')
    assembled = np.empty(raw.shape, np.float64); seen = np.zeros(len(raw), np.uint8)
    for w, fit in enumerate(fits['fits']):
        selected = np.flatnonzero(route == w); transform = fit['alignment']; x = raw[selected].astype(np.float64)
        rotation, offset = np.asarray(transform['rotation']), np.asarray(transform['offset'])
        for axis in range(raw.shape[1]):
            assembled[selected, axis] = np.sum(x*rotation[:, axis], axis=1)*transform['scale']+offset[axis]
        seen[selected] += 1
    np.testing.assert_array_equal(seen, np.ones_like(seen))
    radius = r['parent_RMS_radius']; results = []
    if wide:
        training = a.array(H/'backbone-hierarchy-parents-v1'/case, 'parent263.f32.npy').astype(np.float64)
        centered = training-training.mean(0)
        close(radius, np.sqrt(np.mean(np.sum(centered*centered, axis=1))))
        close(radius, a.receipt(H/'backbone-static-blend-evaluation-v1'/case)['parent_RMS_radius'])
    for fraction in [.25, .5, .75, 1.]:
        label = 'local_fraction'+format(fraction, 'g')
        stored = a.array(folder, label+'-projected.f32.npy')
        if wide:
            narrow = a.array(H/'backbone-static-blend-evaluation-v1'/case, label+'-projected.f32.npy')
            np.testing.assert_array_equal(stored[:262144], narrow[:262144])
            np.testing.assert_array_equal(stored[count:], narrow[262144:])
        expected = (parent.astype(np.float64)*(1-fraction)+assembled*fraction).astype(np.float32)
        # Different FP64 summation order can cross an FP32 rounding boundary.
        # Bound this by two local storage ULPs, plus FP64 arithmetic error near zero.
        error = np.abs(stored.astype(np.float64)-expected.astype(np.float64))
        allowance = 2*np.abs(np.spacing(expected))+64*np.finfo(float).eps*np.maximum(1, np.abs(assembled))
        assert np.all(error <= allowance), 'independent blend assembly mismatch'
        diff = stored.astype(np.float64)-parent
        distance = np.sqrt(np.sum(diff*diff, axis=1))/radius
        close(distance, a.array(folder, label+'-normalized-displacement.f64.npy'))
        for role, selected in [('reference', distance[:count]), ('query', distance[count:])]:
            close(np.quantile(selected, [0, .1, .5, .9, .95, 1]), r['arms'][label][role+'_displacement_quantiles'])
        assert np.all(np.diff(a.array(folder, label+'-recall.f64.npy'), axis=1) >= -1e-13)
        results.append({'local_fraction': fraction, 'maximum_coordinate_arithmetic_error': float(error.max())})
    return {'rows_per_map': len(raw), 'all_static_maps_monotone': True, 'independent_assembly': results,
        'old_prefix_and_query_replay_checked': wide}


def run(kind):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    evaluation_stage, report_stage, family, expected_cases = STAGES[kind]
    evaluation, es = a.stage(evaluation_stage); report, rs = a.stage(report_stage)
    if rs.get('bindings_sha256'):
        a.bind(report/'bindings.json', rs['bindings_sha256'])
        for p, digest in read(report/'bindings.json').items(): a.bind(p, digest)
    exported = {f: rows(report/f) for f in ['all-fixed-contrasts.csv', 'all-cohort-results.csv', 'cohort-macro-and-worst.csv']}
    signatures = lambda c: tuple(str(c.get(f, '')) for f in FIELDS)
    records, cost_rows, count = [], [], {f: 0 for f in exported}
    cases = [(x['name'], x['dimension']) for x in es['cases']]
    assert len(cases) == len(set(cases)) == expected_cases
    for name, d in sorted(cases):
        guard(); case = f'{name}-{d}d'; folder = evaluation/case; r = a.receipt(folder)
        entry = next(x for x in es['cases'] if x['name'] == name and x['dimension'] == d)
        a.bind(folder/'complete.json', entry['receipt_sha256'])
        contrasts = r['inference']['contrasts']; assert len(contrasts) == r['inference']['bootstrap']['family_size'] == family
        signatures_ = [signatures(c) for c in contrasts]; assert len(set(signatures_)) == family
        maps, delta = scores_and_deltas(a, folder, kind, contrasts)
        if kind != 'scaled_wide': close(delta, a.array(folder, 'query-delta.f64.npy'))
        replicates = a.array(folder, 'paired-bootstrap-delta.f64.npy'); assert replicates.shape == (20000, family)
        ci = np.quantile(replicates, [.05/(2*family), 1-.05/(2*family)], axis=0).T
        for j, c in enumerate(contrasts):
            close(c['delta'], math.fsum(delta[:, j])/2048); close(c['conditional_family_adjusted95_interval'], ci[j])
        cohort = H/'cohorts-v1'/name; cr = a.receipt(cohort)
        a.bind(cohort/'labels.json', cr['files']['labels.json']); labels = read(cohort/'labels.json')
        labels['boundary'] = np.where(a.array(H/'static-evaluation-v2'/case, 'query-boundary.bool.npy'), 'boundary', 'interior').tolist()
        grouped = cohort_summary(labels, maps, delta)
        for filename, lines in exported.items():
            selected = [x for x in lines if x['representation'] == name and int(x['dimension']) == d]
            observed = set()
            for row in selected:
                j = signatures_.index(signatures(row))
                identity = (j, row.get('axis'), row.get('group')); assert identity not in observed; observed.add(identity)
                if filename == 'all-fixed-contrasts.csv':
                    close(float(row['delta_pp']), 100*math.fsum(delta[:, j])/2048)
                    close([float(row['CI_low_pp']), float(row['CI_high_pp'])], ci[j]*100)
                elif filename == 'all-cohort-results.csv':
                    mask = np.asarray(labels[row['axis']]) == row['group']; g = grouped[row['axis']]['groups'][row['group']]
                    assert int(row['queries']) == int(mask.sum()) == g['queries']
                    assert (row['eligible'] == 'True') == g['eligible'] == (mask.sum() >= 40)
                    close(float(row['descriptive_delta_pp']), 100*math.fsum(delta[mask, j])/mask.sum())
                else:
                    groups = grouped[row['axis']]; eligible = [g['delta_means'][j] for g in groups['groups'].values() if g['eligible']]
                    assert len(eligible) == int(row['eligible_groups'])
                    assert len(groups['unassessable_groups']) == int(row['unassessable_groups'])
                    if eligible:
                        close(float(row['descriptive_macro_pp']), 100*math.fsum(eligible)/len(eligible))
                        close(float(row['descriptive_worst_pp']), 100*min(eligible))
            expected = (family if filename == 'all-fixed-contrasts.csv' else
                family*sum(len(g['groups']) for g in grouped.values()) if filename == 'all-cohort-results.csv' else family*len(grouped))
            assert len(selected) == expected; count[filename] += len(selected)
        cost_rows.extend(costs(a, name, d, kind))
        diagnostics = {'name': name, 'dimension': d, 'contrasts': family,
            'query_loss_fraction_by_contrast': np.mean(delta < -1e-13, axis=0).tolist(),
            'query_gain_fraction_by_contrast': np.mean(delta > 1e-13, axis=0).tolist()}
        if kind == 'backbone':
            diagnostics['geometry'] = geometry(a, folder)
            tr = np.diff(maps['backbone_fine15'], axis=1)
            loss = np.mean(np.any(tr < -1e-13, axis=1)); close(loss, r['policy_nonmonotone_query_fraction'])
            diagnostics['policy_nonmonotone_query_fraction'] = float(loss)
        elif kind in ['static_blend', 'wide_static_blend']:
            diagnostics['geometry'] = blend_geometry(a, folder, wide=kind == 'wide_static_blend')
        elif kind == 'wide_extension':
            diagnostics['policies'] = {}
            for label, fine in [('long_local_fine15', 'fine200long'), ('backbone_fine15', 'fine263long')]:
                tr = np.diff(maps[label], axis=1); loss = float(np.mean(np.any(tr < -1e-13, axis=1)))
                saved = r['policy_diagnostics'][label]; close(loss, saved['nonmonotone_query_fraction'])
                coverage = a.array(folder/fine, 'source-route-coverage.f64.npy')
                close(float(coverage.mean()), saved['mean_route_source_coverage'])
                for j, t in enumerate(saved['transitions']):
                    close(t['mean_delta'], math.fsum(tr[:, j])/2048)
                    close(t['loss_fraction'], np.mean(tr[:, j] < -1e-13))
                    close(t['quantiles'], np.quantile(tr[:, j], [0, .05, .5, .95, 1]))
                diagnostics['policies'][label] = {'nonmonotone_query_fraction': loss, 'source_route_coverage_mean': float(coverage.mean())}
        elif kind == 'scaled_wide':
            diagnostics['policy_nonmonotone_query_fraction'] = {}
            diagnostics['source_route_coverage'] = {}
            for label in ['parent100_local100', 'parent200_local33']:
                loss = float(np.mean(np.any(np.diff(maps[label], axis=1) < -2e-13, axis=1)))
                close(loss, r['policy_nonmonotone_query_fraction'][label])
                diagnostics['policy_nonmonotone_query_fraction'][label] = loss
                coverage = a.array(folder/label, 'source-route-coverage.f64.npy')
                diagnostics['source_route_coverage'][label] = {'mean': float(coverage.mean()),
                    'quantiles': np.quantile(coverage, [0, .05, .5, .95, 1]).tolist()}
        records.append(diagnostics)
    assert count == {f: len(x) for f, x in exported.items()}
    if kind == 'scaled_wide':
        costroot, cs = a.stage('policy-costs-scaled-wide-v2'); a.bind(costroot/'costs.csv', cs['csv_sha256'])
        exported_cost = rows(costroot/'costs.csv'); assert len(exported_cost) == len(cost_rows) == 48
        seen = set()
        for line in exported_cost:
            k = (line['representation'], int(line['dimension']), line['policy']); assert k not in seen; seen.add(k)
            case = f'{k[0]}-{k[1]}d'; cr = a.receipt(costroot/case)
            for p, digest in cr['input_receipts'].items(): a.bind(p, digest)
            got = next(x for x in cost_rows if (x['representation'], x['dimension'], x['arm']) == k)
            for actual, expected in [('training_row_epochs', 'training_row_epochs'), ('CSR_schedule_checks', 'CSR_schedule_checks'),
                ('fit_seconds', 'sum_recorded_fit_call_seconds'), ('support_coordinate_bytes_if_identified', 'support_coordinate_bytes'),
                ('full_reference_payload_bytes', 'reference_coordinate_route_bytes')]: close(float(line[actual]), got[expected])
            policy = cr['policies'][k[2]]
            assert int(line['references']) == cr['references'] == 1048576
            assert int(line['query_placement_passes']) == policy['required_query_placement_passes']
            assert int(line['coordinate_levels']) == policy['final_coordinate_levels']
            if line['projection_seconds_if_identified']:
                close(float(line['projection_seconds_if_identified']), policy['intrinsic_panel_projection_seconds_if_identified'])
            else: assert policy['intrinsic_panel_projection_seconds_if_identified'] is None
        count['costs.csv'] = len(exported_cost)
    elif kind != 'factorial':
        filename = 'recipe-costs.csv' if kind in ['backbone', 'wide_extension', 'static_blend', 'wide_static_blend'] else 'support-scale-costs.csv'
        exported_cost = rows(report/filename); assert len(exported_cost) == len(cost_rows)
        if kind == 'wide_static_blend':
            a.stage('hierarchy-wide-extension-audit-v1')
            extroot, extsummary = a.stage('hierarchy-wide-extension-report-v1')
            a.bind(extroot/'recipe-costs.csv', extsummary['files']['recipe-costs.csv'])
            inherited_costs = rows(extroot/'recipe-costs.csv')
        seen = set()
        for line in exported_cost:
            key_ = (line['representation'], int(line['dimension']), line['arm']); assert key_ not in seen; seen.add(key_)
            got = next(x for x in cost_rows if (x['representation'], x['dimension'], x['arm']) == key_)
            for actual, expected in [('training_row_epochs' if kind in ['backbone', 'wide_extension', 'static_blend', 'wide_static_blend'] else 'row_epochs', 'training_row_epochs'),
                ('CSR_schedule_checks', 'CSR_schedule_checks'), ('support_coordinate_bytes', 'support_coordinate_bytes'),
                ('sum_recorded_fit_call_seconds' if kind in ['backbone', 'wide_extension', 'static_blend', 'wide_static_blend'] else 'observed_intrinsic_fit_seconds', 'sum_recorded_fit_call_seconds')]:
                close(float(line[actual]), got[expected])
            if kind in ['backbone', 'wide_extension', 'static_blend', 'wide_static_blend']: close(float(line['reference_coordinate_route_bytes']), got['reference_coordinate_route_bytes'])
            else: assert int(line['mapped_coordinate_bytes']) == (1048576+2048)*key_[1]*4
            if kind == 'wide_static_blend':
                is_blend = key_[2].startswith('local_fraction')
                inherited_arm = 'backbone_fine15' if is_blend else key_[2]
                old = next(x for x in inherited_costs if (x['representation'], int(x['dimension']), x['arm']) == (*key_[:2], inherited_arm))
                inherited_fields = ['query_placement_passes', 'original_global_projection_seconds', 'additional_global_projection_seconds',
                    'original_fine_projection_seconds', 'additional_fine_projection_seconds', 'old_local_source_window_call_seconds',
                    'additional_local_source_window_call_seconds', 'shared_original_global_source_stage_seconds', 'shared_wide_global_source_stage_seconds']
                for field in inherited_fields: close(float(line[field]), float(old[field]))
                assert int(line['query_placement_passes']) == (2 if is_blend else 1)
                assert int(line['query_coordinate_route_bytes']) == 2048*key_[1]*4 and int(line['final_coordinate_levels']) == 1
                assert all(int(line[f]) == 0 for f in ['new_fit_calls', 'new_source_search_calls', 'new_placement_calls'])
                original = a.receipt(evaluation/f'{key_[0]}-{key_[1]}d')
                for f in ['composition_seconds', 'scoring_seconds']:
                    close(float(line['additional_'+f]), original['arms'][key_[2]][f] if is_blend else 0.)
        count[filename] = len(exported_cost)
    export(out/'recovered-fit-node-costs.csv', cost_rows)
    write(out/'case-diagnostics.json', records); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'kind': kind, 'seconds': time.monotonic()-tick,
        'cases': len(records), 'rows_audited': count, 'recovered_actual_fit_cost_rows': len(cost_rows),
        'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'),
        'files': {f: sha(out/f) for f in ['case-diagnostics.json', 'recovered-fit-node-costs.csv']},
        'fresh_roles_closed': True, 'scope': 'Independent scalar contrasts, original-family intervals, allcohort coverage,actualfitnodes and optionalgeometrictransitions. No freshsearch ormapoutcomes.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--kind', choices=list(STAGES), required=True)
    with threadpool_limits(limits=2): run(parser.parse_args().kind)
