"""Whole independent geometry, legacy replay and descriptive arithmetic audit."""
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from depth_zoom_curve_math import PREFIX, BUDGETS, MAPS, PAIRS, POPULATIONS, PANELS, Q, Inputs, inputs, cohort_labels, read_compressed, bytes_guard
from depth_wide_math import scalar_geometry
from audit_depth_resolution import stage, complete
from report_metric import export


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Inputs()
    intent = read(H/(PREFIX+'intent-v1.json')); a.bind(H/(PREFIX+'intent-v1.json'))
    for path, digest in intent['prior_bindings'].items(): a.bind(path, digest)
    for name in ['depth-resolution-audit-v1', 'depth-wide-audit-v1']:
        prior, record, _ = stage(a, name); a.bind(prior/'bindings.json', record['bindings_sha256'])
        for path, digest in read(prior/'bindings.json').items(): a.bind(path, digest)
    root, summary, terminal = stage(a, PREFIX+'evaluation-v1')
    expected = {(p,n,d) for p in POPULATIONS for n in PANELS for d in [2,3]}
    assert len(summary['cases']) == 16 and {(c['population'],c['name'],c['dimension']) for c in summary['cases']} == expected
    for path, digest in summary['stage_bindings'].items(): a.bind(path, digest)
    resources = terminal['resources']
    assert resources['peak_group_RSS_bytes'] <= 8*2**30 and resources['minimum_available_host_bytes'] >= 16*2**30
    assert min(resources['minimum_free_bytes'].values()) >= 150*2**30 and resources['peak_GPU_bytes'] == 0
    assert resources['last_allocated_campaign_bytes'] <= 80*2**30
    means, contrasts, checks, crossover = [], [], [], []; all_scores = {}; cohort_total = 0
    for case in summary['cases']:
        guard(); population, name, dimension = case['population'], case['name'], case['dimension']
        key = f'{population}-{name}-{dimension}d'; folder = root/key
        a.bind(folder/'complete.json', case['receipt_sha256']); record = complete(a, folder)
        data = inputs(a, population, name, dimension); nref = data['nref']
        scores = {label:a.array(folder, label+'-recall.f64.npy', record) for label in MAPS}
        all_scores[(population,name,dimension)] = scores
        assert record['inherited_full_recipe_cost_receipt'] == data['inherited_cost_receipt']
        assert record['parent_fit_receipt'] == data['parent_fit_receipt'] and record['inherited_fit_work_unchanged']
        assert record['new_fits'] == record['new_placements'] == record['new_searches'] == 0
        assert record['no_new_inference_or_policy_selection'] and record['all_original_budget_scores_bitexact']
        if population == 'wide':
            original = inputs(a, 'main', name, dimension)
            for label in MAPS:
                np.testing.assert_array_equal(data['points'][label][:262144], original['points'][label][:262144])
                np.testing.assert_array_equal(data['points'][label][nref:], original['points'][label][262144:])
            for label in data['routes']:
                np.testing.assert_array_equal(data['routes'][label][:262144], original['routes'][label][:262144])
                np.testing.assert_array_equal(data['routes'][label][nref:], original['routes'][label][262144:])
            del original
        geometry = []; ip, ids, weights = data['truth']
        for label in MAPS:
            values = scores[label]; assert values.shape == (Q,len(BUDGETS)) and np.isfinite(values).all()
            assert np.all(np.diff(values,axis=1) >= -1e-13) and np.all((values >= -1e-13)&(values <= 1+1e-13))
            old_columns = [BUDGETS.index(b) for b in data['old_budgets']]
            np.testing.assert_array_equal(values[:,old_columns], data['old_scores'][label])
            route = data['routes'].get(label)
            geometry.append(dict(arm=label, **scalar_geometry(data['points'][label], route, data['truth'], values, nref=nref, budgets=BUDGETS)))
            if route is None: coverage = np.ones(Q); counts = np.full(Q,nref)
            else:
                coverage = np.asarray([math.fsum(float(w) for idx,w in zip(ids[ip[q]:ip[q+1]],weights[ip[q]:ip[q+1]]) if route[idx] == route[nref+q])/15 for q in range(Q)])
                by_owner = {int(destination):int(np.count_nonzero(route[:nref] == destination)) for destination in np.unique(route[nref:])}
                counts = np.asarray([by_owner[int(destination)] for destination in route[nref:]])
            assert np.all(values <= coverage[:,None]+1e-13)
            for j,budget in enumerate(BUDGETS):
                row = next(r for r in record['means'] if r['map'] == label and r['budget'] == budget)
                assert row['population'] == population and row['representation'] == name and row['dimension'] == dimension
                expected_numbers = dict(recall_percent=100*math.fsum(values[:,j])/Q, source_coverage_percent=100*math.fsum(coverage)/Q,
                                        reference_count=nref, budget_fraction_global=budget/nref,
                                        median_query_view_references=float(np.median(counts)), minimum_query_view_references=int(counts.min()),
                                        maximum_query_view_references=int(counts.max()),
                                        median_effective_budget_fraction_in_view=float(np.median([min(budget,int(c))/max(1,int(c)) for c in counts])))
                for field,value in expected_numbers.items(): assert abs(row[field]-value) <= 2e-11, (key,label,field)
                means.append(row)
        labels = cohort_labels(a,name,dimension); stored = read_compressed(folder/'all-eligible-cohorts.csv.gz')
        lookup = {(r['axis'],r['group'],r['candidate'],r['control'],int(r['budget'])):r for r in stored}
        assert len(lookup) == len(stored) == record['cohort_rows']; eligible_means = {}; unassessed = []
        checked = 0
        for axis,values in labels.items():
            for group in sorted(set(values)):
                mask = np.asarray(values) == group; count = int(mask.sum())
                if count < 40:
                    unassessed.append(dict(axis=axis,group=group,queries=count)); continue
                for candidate,control in PAIRS:
                    for j,budget in enumerate(BUDGETS):
                        row = lookup[(axis,group,candidate,control,budget)]; delta = scores[candidate][mask,j]-scores[control][mask,j]
                        assert int(row['queries']) == count and row['population'] == population and row['representation'] == name and int(row['dimension']) == dimension
                        value = 100*math.fsum(delta)/count; assert abs(float(row['delta_pp'])-value) <= 2e-11
                        eligible_means.setdefault((candidate,control,budget),[]).append((value,axis,group,count)); checked += 1
        assert checked == len(stored) and unassessed == record['unassessable_groups']; cohort_total += checked
        for candidate,control in PAIRS:
            values = scores[candidate]-scores[control]; nonnegative = []; sign_changes = []; prior_sign = None
            for j,budget in enumerate(BUDGETS):
                row = next(r for r in record['contrasts'] if r['candidate'] == candidate and r['control'] == control and r['budget'] == budget)
                value = 100*math.fsum(values[:,j])/Q; assert abs(row['delta_pp']-value) <= 2e-11
                assert row['query_loss_fraction'] == sum(v < -1e-13 for v in values[:,j])/Q
                assert row['query_gain_fraction'] == sum(v > 1e-13 for v in values[:,j])/Q
                groups = eligible_means[(candidate,control,budget)]; worst = min(g[0] for g in groups)
                assert abs(row['worst_eligible_cohort_delta_pp']-worst) <= 2e-11
                matching = [g for g in groups if g[1] == row['worst_eligible_cohort_axis'] and g[2] == row['worst_eligible_cohort_group']]
                assert len(matching) == 1 and matching[0][3] == row['worst_eligible_cohort_queries'] and abs(matching[0][0]-worst) <= 2e-11
                contrasts.append(row); sign = 0 if abs(value) <= 1e-11 else int(np.sign(value))
                if sign >= 0: nonnegative.append(budget)
                if prior_sign is not None and sign != prior_sign: sign_changes.append([BUDGETS[j-1],budget])
                prior_sign = sign
            crossover.append(dict(population=population,representation=name,dimension=dimension,candidate=candidate,control=control,
                                  nonnegative_mean_budgets=nonnegative,all_observed_sign_change_intervals=sign_changes,
                                  scope='Descriptive grid only; no interpolation, selected threshold, significance or policy acceptance.'))
        checks.append(dict(case=key,geometry=geometry,all_previous_score_cells_bitexact=True,eligible_cohort_cells=checked))
        write(out/'progress.json',dict(status='whole_curve_audit',utc=now(),complete=len(checks),total=16))
    matched = []
    for name in PANELS:
        for dimension in [2,3]:
            main,wide = [all_scores[(p,name,dimension)] for p in ['main','wide']]
            for candidate,control in PAIRS:
                for pair in intent['matched_population_fraction_pairs']:
                    left,right = pair['main_budget'],pair['wide_budget']; assert right == 4*left
                    dm = main[candidate][:,BUDGETS.index(left)]-main[control][:,BUDGETS.index(left)]
                    dw = wide[candidate][:,BUDGETS.index(right)]-wide[control][:,BUDGETS.index(right)]
                    matched.append(dict(representation=name,dimension=dimension,candidate=candidate,control=control,
                                        main_budget=left,wide_budget=right,population_fraction=left/262144,
                                        main_delta_pp=100*math.fsum(dm)/Q,wide_delta_pp=100*math.fsum(dw)/Q,
                                        response_difference_pp=100*math.fsum(dw-dm)/Q,
                                        query_response_loss_fraction=sum(x < -1e-13 for x in dw-dm)/Q))
    assert len(means) == 1152 and len(contrasts) == 1536 and len(matched) == 576 and len(crossover) == 128
    outputs={'all-map-means.csv':means,'all-descriptive-contrasts.csv':contrasts,'population-fraction-comparisons.csv':matched}
    for filename,values in outputs.items():export(out/filename,values)
    write(out/'all-sign-changes.json',crossover);write(out/'case-checks.json',checks);write(out/'bindings.json',a.bindings)
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,cases=16,
                                  descriptive_mean_rows=len(means),descriptive_contrast_rows=len(contrasts),population_fraction_comparisons=len(matched),
                                  eligible_cohort_cells=cohort_total,independent_geometry_cells=sum(g['score_cells'] for c in checks for g in c['geometry']),
                                  evaluation_resources=resources,files={p.name:sha(p) for p in out.iterdir() if p.name in outputs or p.name in ['all-sign-changes.json','case-checks.json']},
                                  bindings_sha256=sha(out/'bindings.json'),verified_bindings=len(a.bindings),artifact_bytes=bytes_guard(),
                                  no_new_inference_or_selection=True,scope=intent['scope']))


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
