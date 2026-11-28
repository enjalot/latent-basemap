"""Complete fixed-map curves without new fitting, placement or policy choice."""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from depth_zoom_curve_math import PREFIX, BUDGETS, MAPS, PAIRS, POPULATIONS, PANELS, Q, Inputs, inputs, cohort_labels, compressed_rows, bytes_guard
from depth_wide_math import completed, routed_scores
from score_math import map_recall, audit
from scaled_math import timing_gate


def one(population, name, dimension, out):
    tick = time.monotonic(); key = f'{population}-{name}-{dimension}d'; root = out/key; root.mkdir(); a = Inputs()
    data = inputs(a, population, name, dimension); nref = data['nref']; scores = {}; witnesses = {}; means = []; contrasts = []
    for label in MAPS:
        guard(); points = data['points'][label]; route = data['routes'].get(label)
        if route is None:
            values, ties = map_recall(points[:nref], points[nref:], *data['truth'], workers=2, budgets=BUDGETS)
            coverage = np.ones(Q); counts = np.full(Q, nref)
            check = audit(points[:nref], points[nref:], *data['truth'], values, count=8, budgets=BUDGETS)
        else:
            values, coverage, details = routed_scores(points, route, data['truth'], nref=nref, budgets=BUDGETS, witnesses=1)
            counts = np.bincount(route[:nref], minlength=int(route.max())+1)[route[nref:]]
            check = dict(windows_with_queries=len(details), witnesses_per_window=1, all_checks_passed=True)
        assert np.all(np.diff(values, axis=1) >= -1e-13) and np.all(values <= coverage[:, None]+1e-13)
        indices = [BUDGETS.index(b) for b in data['old_budgets']]
        np.testing.assert_array_equal(values[:, indices], data['old_scores'][label])
        scores[label] = values; np.save(root/(label+'-recall.f64.npy'), values)
        witnesses[label] = check
        for j, budget in enumerate(BUDGETS):
            means.append(dict(population=population, representation=name, dimension=dimension, map=label, budget=budget,
                              recall_percent=float(values[:, j].mean()*100), source_coverage_percent=float(coverage.mean()*100),
                              reference_count=nref, budget_fraction_global=budget/nref,
                              median_query_view_references=float(np.median(counts)), minimum_query_view_references=int(counts.min()),
                              maximum_query_view_references=int(counts.max()),
                              median_effective_budget_fraction_in_view=float(np.median(np.minimum(budget, counts)/np.maximum(counts, 1)))))
    labels = cohort_labels(a, name, dimension); cohort_rows = []; unassessable = []
    for axis, values in labels.items():
        for group in sorted(set(values)):
            mask = np.asarray(values) == group; size = int(mask.sum())
            if size < 40:
                unassessable.append(dict(axis=axis, group=group, queries=size)); continue
            for candidate, control in PAIRS:
                delta = scores[candidate][mask]-scores[control][mask]
                for j, budget in enumerate(BUDGETS):
                    cohort_rows.append(dict(population=population, representation=name, dimension=dimension, axis=axis, group=group, queries=size,
                                            candidate=candidate, control=control, budget=budget, delta_pp=float(delta[:, j].mean()*100)))
    for candidate, control in PAIRS:
        delta = scores[candidate]-scores[control]
        for j, budget in enumerate(BUDGETS):
            eligible = [r for r in cohort_rows if r['candidate'] == candidate and r['control'] == control and r['budget'] == budget]
            worst = min(eligible, key=lambda r:r['delta_pp'])
            contrasts.append(dict(population=population, representation=name, dimension=dimension, candidate=candidate, control=control, budget=budget,
                                  delta_pp=float(delta[:, j].mean()*100), query_loss_fraction=float(np.mean(delta[:, j] < -1e-13)),
                                  query_gain_fraction=float(np.mean(delta[:, j] > 1e-13)),
                                  worst_eligible_cohort_delta_pp=worst['delta_pp'], worst_eligible_cohort_axis=worst['axis'],
                                  worst_eligible_cohort_group=worst['group'], worst_eligible_cohort_queries=worst['queries']))
    compressed_rows(root/'all-eligible-cohorts.csv.gz', cohort_rows)
    write(root/'complete.json', dict(status='complete', utc=now(), population=population, name=name, dimension=dimension,
                                     seconds=time.monotonic()-tick, references=nref, queries=Q, budgets=BUDGETS, means=means, contrasts=contrasts,
                                     cohort_rows=len(cohort_rows), unassessable_groups=unassessable, geometry_witnesses=witnesses,
                                     all_original_budget_scores_bitexact=True, inherited_full_recipe_cost_receipt=data['inherited_cost_receipt'],
                                     parent_fit_receipt=data['parent_fit_receipt'], inherited_fit_work_unchanged=True,
                                     new_fits=0, new_placements=0, new_searches=0, no_new_inference_or_policy_selection=True,
                                     bindings=a.bindings, files={p.name:sha(p) for p in root.iterdir() if p.name.endswith(('.npy', '.csv.gz'))},
                                     scope='Descriptive curves on exposed queries. New budgets have no new inferential intervals; no selected zoom threshold.'))
    bytes_guard(); return dict(population=population, name=name, dimension=dimension, seconds=time.monotonic()-tick, receipt_sha256=sha(root/'complete.json'))


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Inputs()
    intent = read(H/(PREFIX+'intent-v1.json')); write(out/'intent.json', intent)
    assert intent['budgets'] == BUDGETS and intent['maps'] == MAPS and intent['pairs'] == [dict(candidate=c, control=k) for c,k in PAIRS]
    for stage in ['depth-resolution-audit-v1', 'depth-wide-audit-v1']: completed(a, stage)
    write(out/'space-admission.json', bytes_guard(admission=True)); cases = []
    for name in PANELS:
        for dimension in [2, 3]:
            pair_tick = time.monotonic()
            for population in POPULATIONS:
                cases.append(one(population, name, dimension, out))
                write(out/'progress.json', dict(status='complete_fixed_map_budget_curves', utc=now(), complete=len(cases), total=16))
            if len(cases) == 2:
                write(out/'first-case-pair-timing.json', dict(status='passed', utc=now(), **timing_gate(time.monotonic()-pair_tick, 7, 1, 2700)))
    write(out/'summary.json', dict(status='complete', utc=now(), seconds=time.monotonic()-tick, cases=cases,
                                   descriptive_mean_rows=1152, descriptive_contrast_rows=1536, stage_bindings=a.bindings,
                                   new_fits=0, new_placements=0, new_searches=0, artifact_bytes=bytes_guard(),
                                   scope=intent['scope']))


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
