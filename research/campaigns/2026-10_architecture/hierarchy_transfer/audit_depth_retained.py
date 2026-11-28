"""Independent whole audit of the common-reference retained depth comparison."""
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from depth_retained_math import PREFIX, NREF, N, Q, BUDGETS, Inputs, case_inputs, bytes_guard
from depth_context_math import scalar_view
from depth_wide_math import scalar_geometry
from audit_depth_resolution import complete, stage
from report_metric import export


def verify_statistics(a, name, key, folder, record, scores, intent):
    inf = record['inference']; cols = inf['contrasts']; expected_cols = intent['contrasts']
    assert [{k: c[k] for k in ['candidate', 'control', 'budget']} for c in cols] == expected_cols
    delta = a.array(folder, 'query-delta.f64.npy', record)
    rep = a.array(folder, 'paired-bootstrap-delta.f64.npy', record)
    assert delta.shape == (Q, 32) and rep.shape == (20000, 32)
    assert inf['bootstrap']['seed'] == intent['inference']['seed'] and inf['bootstrap']['family_size'] == 32
    bounds = np.quantile(rep, [.025/32, 1-.025/32], axis=0).T
    rng = np.random.default_rng(intent['inference']['seed']); draws = 0
    for begin in range(0, 20000, 128):
        sample = rng.integers(Q, size=(min(128, 20000-begin), Q))
        for draw in sorted({0, 127, 128, 9999, 19999}.intersection(range(begin, begin+len(sample)))):
            expected = [math.fsum(delta[sample[draw-begin], j])/Q for j in range(32)]
            np.testing.assert_allclose(rep[draw], expected, atol=2e-13, rtol=0); draws += 1
    assert draws == 5; contrasts = []
    for j, c in enumerate(cols):
        b = BUDGETS.index(c['budget'])
        np.testing.assert_array_equal(delta[:, j], scores[c['candidate']][:, b]-scores[c['control']][:, b])
        mean = math.fsum(delta[:, j])/Q; assert abs(mean-c['delta']) < 2e-13
        np.testing.assert_allclose(bounds[j], c['conditional_family_adjusted95_interval'], rtol=0, atol=2e-13)
        assert c['loss_fraction'] == sum(v < -1e-13 for v in delta[:, j])/Q
        assert c['gain_fraction'] == sum(v > 1e-13 for v in delta[:, j])/Q
        contrasts.append(dict(representation=name, dimension=record['dimension'], candidate=c['candidate'], control=c['control'], budget=c['budget'],
                              delta_pp=100*mean, CI_low_pp=100*bounds[j, 0], CI_high_pp=100*bounds[j, 1], query_loss_fraction=c['loss_fraction'], original_family_size=32))
    roles = H/'evaluation-panels-v1'/name; rr = complete(a, roles)
    families = a.array(roles, 'query-family.npy', rr); assert len(np.unique(families)) == Q
    assert inf['role_receipt_sha256'] == a.bind(roles/'complete.json')
    cohorts = H/'cohorts-v1'/name; cr = complete(a, cohorts)
    assert cr['role_receipt_sha256'] == a.bind(roles/'complete.json')
    axes = read(cohorts/'labels.json')
    boundary = a.array(H/'static-evaluation-v2'/key, 'query-boundary.bool.npy')
    assert inf['boundary_sha256'] == a.bind(H/'static-evaluation-v2'/key/'query-boundary.bool.npy')
    axes['boundary'] = np.where(boundary, 'boundary', 'interior'); assert set(axes) == set(inf['cohorts'])
    rows = []
    for axis, labels in axes.items():
        labels = np.asarray(labels); groups = inf['cohorts'][axis]; eligible = []
        assert set(groups['groups']) == set(np.unique(labels))
        for label, group in groups['groups'].items():
            mask = labels == label; size = int(mask.sum()); assert size == group['queries'] and group['eligible'] == (size >= 40)
            means = [math.fsum(delta[mask, j])/size for j in range(32)]
            np.testing.assert_allclose(group['delta_means'], means, rtol=0, atol=2e-13)
            if size >= 40: eligible.append(means)
            for j, c in enumerate(cols):
                rows.append(dict(representation=name, dimension=record['dimension'], axis=axis, group=label, queries=size, eligible=size >= 40,
                                 candidate=c['candidate'], control=c['control'], budget=c['budget'], delta_pp=100*means[j]))
        assert set(groups['unassessable_groups']) == {k for k, g in groups['groups'].items() if not g['eligible']}
        for field, values in [('eligible_macro', np.mean(eligible, axis=0) if eligible else None), ('worst_eligible', np.min(eligible, axis=0) if eligible else None)]:
            if values is None: assert groups[field] is None
            else: np.testing.assert_allclose(groups[field], values, rtol=0, atol=2e-13)
    return contrasts, rows, draws


def verify_common_costs(data, record, dimension):
    mapping = {'fine16': ('main', 'fine16'), 'fine64': ('main', 'fine64_refit'),
               'overlap': ('context', 'target'), 'policy16': ('main', 'policy16'),
               'policy64': ('main', 'policy64'), 'policy_three': ('main', 'policy_three'),
               'overlap_policy': ('context', 'target_policy'),
               'overlap_three': ('context', 'target_three'), 'flat563': ('main', 'flat563')}
    checks = 0
    changed = {'reference_coordinate_route_bytes', 'extra_reference_copies',
               'secondary_coordinate_id_destination_bytes', 'recorded_full_panel_placement_seconds', 'scope'}
    for label, (source, inherited) in mapping.items():
        old = data[source]['full_recipe_costs'][inherited]
        cost = record['full_recipe_costs'][label]
        for field, value in old.items():
            if field not in changed:
                assert cost[field] == value, (label, field); checks += 1
        copies = data['copies'] if label.startswith('overlap') else 0
        extra_bytes = copies*(4*dimension+5)
        expected = dict(reference_coordinate_route_bytes=NREF*(4*dimension*old['reference_coordinate_levels']+old['route_bytes_per_reference'])+extra_bytes,
                        original_reference_coordinate_route_bytes=old['reference_coordinate_route_bytes'],
                        extra_reference_copies=copies, secondary_coordinate_id_destination_bytes=extra_bytes,
                        recorded_full_panel_placement_seconds=None, common_panel_only_placement_seconds=None,
                        original_whole_panel_observations={k:v for k,v in old.items() if 'seconds' in k})
        for field, value in expected.items():
            assert cost[field] == value, (label, field); checks += 1
    parent = record['full_recipe_costs']['parent263']; fit = data['parent_fit']
    for field, value in dict(fit_row_epochs=N*263, fit_calls=1, query_placement_passes=1,
                             fit_schedule_edge_checks=fit['directed_edges_after_pruning']*263,
                             recorded_fit_call_seconds=fit['seconds'], original_fit_records=[fit],
                             support_coordinate_bytes=N*dimension*4,
                             reference_coordinate_route_bytes=NREF*dimension*4,
                             query_coordinate_route_bytes=Q*dimension*4,
                             common_panel_only_placement_seconds=None).items():
        assert parent[field] == value; checks += 1
    retained = record['full_recipe_costs']['retained_incumbent']
    for field in ['fit_row_epochs', 'fit_calls', 'query_placement_passes', 'support_coordinate_bytes',
                  'source_index_embedding_metadata_bytes', 'isolated_end_to_end_wall_seconds']:
        assert retained[field] is None; checks += 1
    assert retained['reference_coordinate_route_bytes'] == NREF*dimension*4
    assert retained['query_coordinate_route_bytes'] == Q*dimension*4
    return checks+2


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Inputs()
    intent = read(H/(PREFIX+'intent-v1.json')); a.bind(H/(PREFIX+'intent-v1.json'))
    for path, digest in intent['prior_bindings'].items(): a.bind(path, digest)
    for name in ['depth-resolution-audit-v1', 'depth-context-audit-v1', 'retained-replay-audit-v1']:
        prior, summary, _ = stage(a, name)
        a.bind(prior/'bindings.json', summary['bindings_sha256'])
        for path, digest in read(prior/'bindings.json').items(): a.bind(path, digest)
    root, summary, terminal = stage(a, PREFIX+'evaluation-v1')
    assert len(summary['cases']) == 2 and {c['dimension'] for c in summary['cases']} == {2, 3}
    assert all(c['name'] == 'openalex' for c in summary['cases'])
    for path, digest in summary['stage_bindings'].items(): a.bind(path, digest)
    resource = terminal['resources']
    assert resource['peak_group_RSS_bytes'] <= 8*2**30 and resource['minimum_available_host_bytes'] >= 16*2**30
    assert min(resource['minimum_free_bytes'].values()) >= 150*2**30 and resource['peak_GPU_bytes'] == 0
    assert resource['last_allocated_campaign_bytes'] <= 80*2**30
    contrasts, cohorts, costs, components, transitions, checks = [], [], [], [], [], []
    for case in summary['cases']:
        guard(); dimension = case['dimension']; key = f'openalex-{dimension}d'; folder = root/key
        a.bind(folder/'complete.json', case['receipt_sha256']); record = complete(a, folder)
        data = case_inputs(a, dimension); points, routes, truth = data['points'], data['routes'], data['truth']
        scores = {label: a.array(folder, label+'-recall.f64.npy', record) for label in record['full_recipe_costs']}
        coverage = {label: a.array(folder, label+'-coverage.f64.npy', record) for label in ['fine16', 'fine64', 'overlap']}
        old = a.array(folder, 'overlap-old-truth-recall.f64.npy', record)
        chosen = np.unique(np.linspace(0, Q-1, 32).astype(int)); geometry = []
        for label in points:
            witness = scalar_geometry(points[label], routes.get(label), truth, scores[label], nref=NREF, budgets=BUDGETS)
            geometry.append(dict(arm=label, scalar_cells=witness['score_cells'], **witness))
        secondary = np.full(NREF, -1, np.int16); seen = np.zeros(Q, np.uint8)
        for window, (extra_ids, extra_points) in enumerate(data['windows']):
            assert np.all(secondary[extra_ids] == -1); secondary[extra_ids] = window
            refs = np.flatnonzero(routes['fine64'][:NREF] == window)
            query_ids = chosen[routes['fine64'][NREF+chosen] == window]
            allrefs = np.r_[refs, extra_ids]; coordinates = np.r_[points['fine64'][refs], extra_points]
            geometry.append(dict(arm='overlap', window=window,
                                 **scalar_view(allrefs, coordinates, len(refs), query_ids, points['fine64'][NREF+query_ids],
                                               truth, scores['overlap'][query_ids], old[query_ids])))
            seen[query_ids] += 1
        assert np.all(seen[chosen] == 1) and int((secondary >= 0).sum()) == data['copies'] == record['extra_reference_copies']
        ip, ids, weights = truth
        for label in coverage:
            primary = routes['fine16'] if label == 'fine16' else routes['fine64']
            for q in range(Q):
                destination = primary[NREF+q]; lo, hi = ip[q:q+2]
                expected = math.fsum(float(weight) for idx, weight in zip(ids[lo:hi], weights[lo:hi])
                                     if primary[idx] == destination or (label == 'overlap' and secondary[idx] == destination))/15
                assert abs(expected-coverage[label][q]) <= 1e-13
            assert np.all(scores[label] <= coverage[label][:, None]+1e-13)
            assert abs(record['source_coverage_means'][label]-math.fsum(coverage[label])/Q) < 2e-13
        assert np.all(coverage['fine64'] <= coverage['overlap']+1e-13)
        assert np.all(coverage['overlap'] <= coverage['fine16']+1e-13)
        assert np.all(old <= scores['fine64']+1e-13) and np.all(old <= scores['overlap']+1e-13)
        for j, b in enumerate(BUDGETS):
            competition = math.fsum(old[:, j]-scores['fine64'][:, j])/Q
            recovery = math.fsum(scores['overlap'][:, j]-old[:, j])/Q
            net = math.fsum(scores['overlap'][:, j]-scores['fine64'][:, j])/Q
            assert abs(competition+recovery-net) < 2e-13
            assert abs(competition-record['competition_delta_mean'][j]) < 2e-13
            assert abs(recovery-record['newly_eligible_truth_recovery_mean'][j]) < 2e-13
            components.append(dict(representation='openalex', dimension=dimension, budget=b,
                                   competition_delta_pp=100*competition, newly_eligible_truth_recovery_pp=100*recovery, net_delta_pp=100*net,
                                   exclusive64_coverage_percent=100*math.fsum(coverage['fine64'])/Q,
                                   overlap_coverage_percent=100*math.fsum(coverage['overlap'])/Q,
                                   exclusive16_coverage_percent=100*math.fsum(coverage['fine16'])/Q))
        for policy in ['policy16', 'policy64', 'policy_three', 'overlap_policy', 'overlap_three']:
            for j, definition in enumerate(intent['arms'][policy]):
                label, budget = definition.split('@'); assert int(budget) == BUDGETS[j]
                np.testing.assert_array_equal(scores[policy][:, j], scores[label][:, j])
            for j, transition in enumerate(record['transitions'][policy]):
                diff = scores[policy][:, j+1]-scores[policy][:, j]
                assert transition['from_budget'] == BUDGETS[j] and transition['to_budget'] == BUDGETS[j+1]
                assert abs(transition['mean_delta']-math.fsum(diff)/Q) < 2e-13
                assert transition['loss_fraction'] == sum(x < -1e-13 for x in diff)/Q
                np.testing.assert_allclose(transition['quantiles'], np.quantile(diff, [0, .05, .5, .95, 1]), atol=2e-13, rtol=0)
                transitions.append(dict(representation='openalex', dimension=dimension, policy=policy,
                                        from_budget=BUDGETS[j], to_budget=BUDGETS[j+1], delta_pp=100*transition['mean_delta'],
                                        query_loss_fraction=transition['loss_fraction']))
        legacyroot = H/'incumbent-evaluation-v3'/key; legacy = complete(a, legacyroot)
        for label, filename in [('retained_incumbent', 'retained-incumbent-recall.f64.npy'), ('parent263', 'large_flat263long-recall.f64.npy')]:
            np.testing.assert_array_equal(scores[label], a.array(legacyroot, filename, legacy))
        assert record['retained_and_parent_legacy_scores_bitexact'] and record['query_motion_unchanged']
        assert record['main_query_motion_receipt_sha256'] == data['main_receipt_sha256']
        assert record['new_fits'] == record['new_placements'] == record['new_source_searches'] == 0 and not record['fresh_query_access']
        cr, co, draws = verify_statistics(a, 'openalex', key, folder, record, scores, intent)
        contrasts.extend(cr); cohorts.extend(co)
        cost_checks = verify_common_costs(data, record, dimension)
        costs.extend(dict(representation='openalex', dimension=dimension, recipe=label, **cost) for label, cost in record['full_recipe_costs'].items())
        for label, values in scores.items():
            np.testing.assert_allclose(record['score_means'][label], [math.fsum(values[:, j])/Q for j in range(4)], atol=2e-13, rtol=0)
            assert np.isfinite(values).all() and np.all((values >= -1e-13) & (values <= 1+1e-13))
        checks.append(dict(case=key, independent_geometry=geometry, independent_bootstrap_draws=draws,
                           independent_cost_cells=cost_checks, all_query_coverage_checked=True,
                           parent_and_retained_legacy_scores_bitexact=True))
    assert len(contrasts) == 64 and len(costs) == 22 and len(components) == 8 and len(transitions) == 30
    outputs = {'all-contrasts.csv': contrasts, 'all-cohorts.csv': cohorts,
               'competition-components.csv': components, 'all-transitions.csv': transitions}
    for filename, values in outputs.items(): export(out/filename, values)
    write(out/'all-costs.json', costs); write(out/'case-checks.json', checks); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', dict(status='complete', utc=now(), seconds=time.monotonic()-tick, cases=2,
                                   contrasts=len(contrasts), cohort_rows=len(cohorts), full_recipe_costs=len(costs),
                                   component_rows=len(components), transition_rows=len(transitions),
                                   independent_geometry_cells=sum(g['scalar_cells'] for c in checks for g in c['independent_geometry']),
                                   independent_bootstrap_draws=sum(c['independent_bootstrap_draws'] for c in checks),
                                   independent_cost_cells=sum(c['independent_cost_cells'] for c in checks),
                                   evaluation_resources=resource, files={p.name:sha(p) for p in out.iterdir() if p.name in outputs or p.name in ['all-costs.json', 'case-checks.json']},
                                   bindings_sha256=sha(out/'bindings.json'), verified_bindings=len(a.bindings), artifact_bytes=bytes_guard(),
                                   scope='All64 frozen contrasts on common217782 references and original exposed2048query families. Retained/parent scores replay exactly. Historical retained work unknown; no matched-work or fresh-confirmation claim.'))


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()

