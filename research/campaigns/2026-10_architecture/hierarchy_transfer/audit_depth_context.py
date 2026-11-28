"""Whole independent audit of secondary membership, placement, scores and costs."""
import math
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now, array_sha
from depth_context_math import PREFIX, N, Q, BUDGETS, Inputs, scalar_view, bytes_guard
from depth_wide_math import TRUTH
from audit_depth_resolution import complete, stage, source_witness, verify_costs
from projection import project
from report_metric import export


def verify_routes(primary, votes, target, shuffled, dimension, seed):
    order = np.argsort(-votes, axis=1, kind='stable')
    others = order[order != (primary % 4)[:, None]].reshape(len(primary), 3)
    second = others[:, 0]; maximum = np.take_along_axis(votes, second[:, None], axis=1)[:, 0]
    expected = np.where(maximum > 0, 4*(primary.astype(np.int16)//4)+second, -1)
    np.testing.assert_array_equal(target, expected)
    eligible = target >= 0; np.testing.assert_array_equal(eligible, shuffled >= 0)
    transitions = []
    for owner in range(64):
        positions = np.flatnonzero(eligible & (primary == owner))
        permutation = np.random.default_rng(seed+1000*dimension+owner).permutation(len(positions))
        np.testing.assert_array_equal(shuffled[positions], target[positions[permutation]])
        first = np.bincount(target[positions], minlength=64)
        second_counts = np.bincount(shuffled[positions], minlength=64)
        np.testing.assert_array_equal(first, second_counts); transitions.append(first.tolist())
    for secondary in [target, shuffled]:
        assert np.all(secondary[eligible] != primary[eligible])
        np.testing.assert_array_equal(secondary[eligible]//4, primary[eligible]//4)
    return dict(eligible_references=int(eligible.sum()), primary_to_secondary_counts=transitions,
                unchanged_destination_fraction=float(np.mean(target[eligible] == shuffled[eligible])) if eligible.any() else None)


def verify_statistics(a, name, key, folder, record, scores, intent):
    inf = record['inference']; cols = inf['contrasts']; expected_cols = intent['contrasts']
    assert [{k: c[k] for k in ['candidate', 'control', 'budget']} for c in cols] == expected_cols
    delta = a.array(folder, 'query-delta.f64.npy', record)
    rep = a.array(folder, 'paired-bootstrap-delta.f64.npy', record)
    assert delta.shape == (Q, 24) and rep.shape == (20000, 24)
    assert inf['bootstrap']['seed'] == intent['inference']['seed'] and inf['bootstrap']['family_size'] == 24
    bounds = np.quantile(rep, [.025/24, 1-.025/24], axis=0).T
    rng = np.random.default_rng(intent['inference']['seed']); draws = 0
    for begin in range(0, 20000, 128):
        sample = rng.integers(Q, size=(min(128, 20000-begin), Q))
        for draw in sorted({0, 127, 128, 9999, 19999}.intersection(range(begin, begin+len(sample)))):
            expected = [math.fsum(delta[sample[draw-begin], j])/Q for j in range(24)]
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
                              delta_pp=100*mean, CI_low_pp=100*bounds[j, 0], CI_high_pp=100*bounds[j, 1], query_loss_fraction=c['loss_fraction'], original_family_size=24))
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
            means = [math.fsum(delta[mask, j])/size for j in range(24)]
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


def verify_context_costs(a, key, dimension, main, placed, record):
    count = placed['extra_copies_per_arm']; checks = verify_costs(a, key, dimension, main)
    mapping = dict(target='fine64_refit', shuffled='fine64_refit', exclusive64='fine64_refit', fine16='fine16',
                   target_policy='policy64', target_three='policy_three', flat413='flat413', flat563='flat563')
    assert set(record['full_recipe_costs']) == set(mapping)
    for label, inherited in mapping.items():
        augmented = label in ['target', 'shuffled', 'target_policy', 'target_three']
        cost = record['full_recipe_costs'][label]; original = main['full_recipe_costs'][inherited]
        for field, value in original.items():
            if field not in ['scope', 'reference_coordinate_route_bytes', 'recorded_full_panel_placement_seconds']:
                assert cost[field] == value; checks += 1
        copies = count if augmented else 0
        expected = dict(inherited_recipe=inherited, extra_reference_copies=copies,
                        secondary_coordinate_id_destination_bytes=copies*(4*dimension+5),
                        reference_coordinate_route_bytes=original['reference_coordinate_route_bytes']+copies*(4*dimension+5),
                        original_primary_and_query_placement_seconds=original['recorded_full_panel_placement_seconds'],
                        recorded_full_panel_placement_seconds=None if augmented else original['recorded_full_panel_placement_seconds'],
                        isolated_secondary_search_seconds=None if augmented else 0,
                        isolated_secondary_placement_seconds=None if augmented else 0,
                        joint_secondary_search_seconds_nonadditive=placed['source_seconds'] if augmented else None,
                        joint_secondary_placement_seconds_nonadditive=placed['sum_union_placement_call_seconds'] if augmented else None,
                        joint_secondary_stage_seconds_nonadditive=placed['seconds'] if augmented else None)
        for field, value in expected.items(): assert cost[field] == value; checks += 1
    return checks


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Inputs()
    a.bind(H/(PREFIX+'intent-v1.json')); intent = read(H/(PREFIX+'intent-v1.json'))
    original, summary, _ = stage(a, 'depth-resolution-audit-v1')
    a.bind(original/'bindings.json', summary['bindings_sha256'])
    for path, digest in read(original/'bindings.json').items(): a.bind(path, digest)
    stages = {}; resources = []
    expected_cases = {(n, d) for n in intent['panels'] for d in intent['dimensions']}
    for label in ['placement', 'evaluation']:
        root, summary, terminal = stage(a, PREFIX+label+'-v1'); stages[label] = (root, summary)
        assert len(summary['cases']) == 8 and {(c['name'], c['dimension']) for c in summary['cases']} == expected_cases
        for path, digest in summary['stage_bindings'].items(): a.bind(path, digest)
        resource = terminal['resources']; cap = 24 if label == 'placement' else 16
        assert resource['peak_group_RSS_bytes'] <= cap*2**30 and resource['minimum_available_host_bytes'] >= 16*2**30
        assert min(resource['minimum_free_bytes'].values()) >= 150*2**30 and resource['peak_GPU_bytes'] <= 30e9
        assert resource['last_allocated_campaign_bytes'] <= 80*2**30
        resources.append(dict(stage=label, terminal_sha256=a.bind(root/'terminal.json'), seconds=terminal['seconds'], resources=resource))
    contrasts, cohorts, components, costs, transitions, checks = [], [], [], [], [], []
    for case in stages['evaluation'][1]['cases']:
        guard(); name = case['name']; dimension = case['dimension']; key = f'{name}-{dimension}d'
        folder = stages['evaluation'][0]/key; a.bind(folder/'complete.json', case['receipt_sha256']); r = complete(a, folder)
        placed = stages['placement'][0]/key; pl = complete(a, placed)
        pc = next(c for c in stages['placement'][1]['cases'] if c['name'] == name and c['dimension'] == dimension)
        a.bind(placed/'complete.json', pc['receipt_sha256'])
        main = H/'depth-resolution-evaluation-v1'/key; mr = complete(a, main)
        assert pl['main_evaluation_receipt_sha256'] == a.bind(main/'complete.json')
        source = H/'depth-resolution-source-v1'/key; sr = complete(a, source)
        primary = a.array(source, 'route64.u8.npy', sr); votes = a.array(source, 'child-votes.i16.npy', sr)
        routes = {label: a.array(placed, label+'-secondary.i16.npy', pl) for label in ['target', 'shuffled']}
        route_check = verify_routes(primary[:N], votes[:N], routes['target'], routes['shuffled'], dimension, intent['shuffle_seed'])
        assert route_check['eligible_references'] == pl['extra_copies_per_arm']
        points = a.array(main, 'per-view64-raw.f32.npy', mr)
        scores = {label: a.array(folder, label+'-recall.f64.npy', r) for label in r['full_recipe_costs']}
        old_scores = {label: a.array(folder, label+'-old-truth-recall.f64.npy', r) for label in routes}
        coverage = {label: a.array(folder, label+'-source-coverage.f64.npy', r) for label in routes}
        truthroot = H/'source-search-v1'/name; tr = complete(a, truthroot); truth = [a.array(truthroot, f, tr) for f in TRUTH]
        ip, truth_ids, weights = truth
        parents = H/'depth-resolution-parents-v1'/key; pr = complete(a, parents)
        maps = H/'depth-resolution-maps-v1'/key; mp = complete(a, maps)
        train = a.array(H/'training-panels-v1'/name, 'vectors.f32.npy', mmap=True)
        refs = a.array(H/'evaluation-panels-v1'/name, 'reference-vectors.f32.npy', mmap=True)
        windows = read(placed/'window-receipts.json'); assert len(windows) == 64
        chosen_queries = np.unique(np.linspace(0, Q-1, 32).astype(int))
        geometry, source_checks, projection_cells = [], [], 0
        union_count = 0
        for window, w in enumerate(windows):
            guard(); assert w['window'] == window and not w['source_arrays_persisted']
            positions = a.array(placed, f'w{window:02d}-positions.i32.npy', pl)
            expected = np.flatnonzero((routes['target'] == window) | (routes['shuffled'] == window)).astype(np.int32)
            np.testing.assert_array_equal(positions, expected); assert w['positions_array_sha256'] == array_sha(positions)
            extra = a.array(placed, f'w{window:02d}-coordinates.f32.npy', pl)
            assert w['projected_array_sha256'] == array_sha(extra) and len(extra) == len(positions) == w['union_extra_references']
            union_count += len(positions)
            ids = a.array(parents, f'w{window:02d}-ids.i32.npy', pr)
            assert w['ids_sha256'] == a.bind(parents/f'w{window:02d}-ids.i32.npy')
            selected = np.unique(np.linspace(0, len(positions)-1, min(8, len(positions))).astype(int)) if len(positions) else np.empty(0, np.int32)
            np.testing.assert_array_equal(selected, w['witness_relative_positions']); np.testing.assert_array_equal(positions[selected], w['witness_global_positions'])
            if len(positions):
                sq = w['source_qualification']; assert sq['mean_recall'] >= .995 and sq['min_recall'] >= .98 and sq['max_score_error'] <= 1e-12
                nn = np.asarray(w['witness_nearest'], np.int32); cos = np.asarray(w['witness_cosine'], np.float64)
                assert nn.shape == cos.shape == (len(selected), 30)
                source_checks.append(source_witness(train[ids], refs[positions[selected]], nn, cos))
                fixed = a.array(maps, f'w{window:02d}-raw.f32.npy', mp)
                independent = project(fixed, nn, cos, batch=3, parallel=False)
                np.testing.assert_array_equal(independent, extra[selected]); np.testing.assert_array_equal(independent, np.asarray(w['witness_projected_coordinates'], np.float32))
                projection_cells += len(selected)*dimension
                assert w['placement']['canary']['serial_batch3_parallel_batch4_bit_exact'] and w['placement']['canary']['public_single_query_bit_exact']
                assert w['placement']['mixed_placement']['mixed_old_new_serial_parallel_batch_bitexact']
            assert w['placement']['production_witnesses_bitexact']
            original_refs = np.flatnonzero(primary[:N] == window); query_ids = chosen_queries[primary[N+chosen_queries] == window]
            for label, secondary in routes.items():
                mask = secondary[positions] == window
                allrefs = np.r_[original_refs, positions[mask]]; allpoints = np.r_[points[original_refs], extra[mask]]
                assert w[label+'_copies'] == int(mask.sum())
                viewcheck = r['view_checks'][window]; assert viewcheck['window'] == window
                assert viewcheck['candidate_counts'][label] == len(allrefs)
                geometry.append(scalar_view(allrefs, allpoints, len(original_refs), query_ids, points[N+query_ids], truth,
                                            scores[label][query_ids], old_scores[label][query_ids]))
        assert union_count == pl['union_reference_view_pairs']
        assert pl['maximum_inflight_windows'] == 2 and not pl['source_arrays_persisted'] and pl['new_fits'] == 0
        assert abs(math.fsum(w['source_seconds'] for w in windows)-pl['source_seconds']) < 1e-9
        assert abs(math.fsum(w['placement']['seconds'] for w in windows)-pl['sum_union_placement_call_seconds']) < 1e-9
        cv64 = a.array(main, 'source-coverage64.f64.npy', mr); cv16 = a.array(main, 'source-coverage16.f64.npy', mr)
        for label, secondary in routes.items():
            for q in range(Q):
                w = primary[N+q]; lo, hi = ip[q:q+2]
                expected = math.fsum(float(weight) for idx, weight in zip(truth_ids[lo:hi], weights[lo:hi]) if primary[idx] == w or secondary[idx] == w)/15
                assert abs(expected-coverage[label][q]) <= 1e-13
            assert np.all(coverage[label] >= cv64-1e-13) and np.all(coverage[label] <= cv16+1e-13)
            assert np.all(old_scores[label] <= scores['exclusive64']+1e-13) and np.all(old_scores[label] <= scores[label]+1e-13)
            assert np.all(scores[label] <= coverage[label][:, None]+1e-13)
            assert np.all(np.diff(scores[label], axis=1) >= -1e-13)
            recorded = r['mass_components'][label]
            for j, b in enumerate(BUDGETS):
                loss = math.fsum(float(o)-float(c) for o, c in zip(old_scores[label][:, j], scores['exclusive64'][:, j]))/Q
                recovery = math.fsum(float(t)-float(o) for t, o in zip(scores[label][:, j], old_scores[label][:, j]))/Q
                assert abs(loss-recorded['competition_delta_mean'][j]) <= 2e-13 and abs(recovery-recorded['newly_eligible_truth_recovery_mean'][j]) <= 2e-13
                net = math.fsum(scores[label][:, j]-scores['exclusive64'][:, j])/Q; assert abs(net-loss-recovery) < 2e-13
                components.append(dict(representation=name, dimension=dimension, arm=label, budget=b, competition_delta_pp=100*loss,
                                       newly_eligible_truth_recovery_pp=100*recovery, net_delta_pp=100*net,
                                       source_coverage_percent=100*math.fsum(coverage[label])/Q,
                                       source_coverage_gain_pp=100*math.fsum(coverage[label]-cv64)/Q))
            assert abs(recorded['source_coverage_mean']-math.fsum(coverage[label])/Q) < 2e-13
            assert abs(recorded['source_coverage_gain_mean']-math.fsum(coverage[label]-cv64)/Q) < 2e-13
        for label, inherited in [('exclusive64', 'fine64_refit'), ('fine16', 'fine16'), ('flat413', 'flat413'), ('flat563', 'flat563')]:
            np.testing.assert_array_equal(scores[label], a.array(main, inherited+'-recall.f64.npy', mr))
        parent = a.array(H/'large-evaluation-v1'/key, 'flat263-long-recall.f64.npy'); allscores = {**scores, 'parent263': parent}
        for label in ['target_policy', 'target_three']:
            for j, definition in enumerate(intent['arms'][label]):
                arm, budget = definition.split('@'); assert int(budget) == BUDGETS[j]
                np.testing.assert_array_equal(scores[label][:, j], allscores[arm][:, j])
            for j, t in enumerate(r['transitions'][label]):
                diff = scores[label][:, j+1]-scores[label][:, j]
                assert t['from_budget'] == BUDGETS[j] and t['to_budget'] == BUDGETS[j+1]
                assert abs(t['mean_delta']-math.fsum(diff)/Q) < 2e-13 and t['loss_fraction'] == sum(v < -1e-13 for v in diff)/Q
                np.testing.assert_allclose(t['quantiles'], np.quantile(diff, [0, .05, .5, .95, 1]), rtol=0, atol=2e-13)
                transitions.append(dict(representation=name, dimension=dimension, policy=label, from_budget=t['from_budget'], to_budget=t['to_budget'], delta_pp=100*t['mean_delta'], query_loss_fraction=t['loss_fraction']))
        assert r['primary_coordinates_unchanged'] and r['query_motion_unchanged'] and r['main_query_motion_receipt_sha256'] == a.bind(main/'complete.json')
        cr, co, draws = verify_statistics(a, name, key, folder, r, scores, intent); contrasts.extend(cr); cohorts.extend(co)
        cost_checks = verify_context_costs(a, key, dimension, mr, pl, r)
        costs.extend(dict(representation=name, dimension=dimension, recipe=label, **cost) for label, cost in r['full_recipe_costs'].items())
        for label, values in scores.items(): np.testing.assert_allclose(r['score_means'][label], [math.fsum(values[:, j])/Q for j in range(4)], rtol=0, atol=2e-13)
        checks.append(dict(case=key, route_check=route_check, independent_geometry=geometry, independent_source_witnesses=source_checks,
                           independent_projection_scalar_cells=projection_cells, independent_bootstrap_draws=draws, independent_cost_cells=cost_checks))
    assert len(contrasts) == 192 and len(costs) == 64 and len(components) == 64 and len(transitions) == 48
    outputs = {'all-contrasts.csv': contrasts, 'all-cohorts.csv': cohorts, 'competition-components.csv': components, 'all-transitions.csv': transitions}
    for filename, rows in outputs.items(): export(out/filename, rows)
    write(out/'all-costs.json', costs); write(out/'case-checks.json', checks); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', dict(status='complete', utc=now(), seconds=time.monotonic()-tick, cases=8,
                                   contrasts=len(contrasts), cohort_rows=len(cohorts), full_recipe_costs=len(costs),
                                   component_rows=len(components), transition_rows=len(transitions),
                                   independent_geometry_cells=sum(g['scalar_cells'] for c in checks for g in c['independent_geometry']),
                                   independent_source_rows=sum(g['rows'] for c in checks for g in c['independent_source_witnesses']),
                                   independent_projection_scalar_cells=sum(c['independent_projection_scalar_cells'] for c in checks),
                                   independent_bootstrap_draws=sum(c['independent_bootstrap_draws'] for c in checks), resources=resources,
                                   files={p.name: sha(p) for p in out.iterdir() if p.name in outputs or p.name in ['all-costs.json', 'case-checks.json']},
                                   bindings_sha256=sha(out/'bindings.json'), verified_bindings=len(a.bindings), artifact_bytes=bytes_guard(),
                                   scope='All8cases, sampled independent source/placement and geometry witnesses, all membership counts, query coverage, statistical cells and full costs. Original development queries; no fresh confirmation or production promotion.'))


if __name__ == '__main__':
    numba.set_num_threads(2)
    with threadpool_limits(limits=2): run()
