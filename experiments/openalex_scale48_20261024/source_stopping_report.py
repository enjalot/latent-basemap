"""Mutable full metric delivery for explicit source-stopping selection."""
from .common import *
from . import source_stopping_routing as experiment
from .global_structure_core import family_summary
import csv
import io
import numpy as np
LABELS = ['B15', 'B250', 'B2000', 'FFR 0.01%', 'FFR 0.1%', 'FFR 1%']

def collect():
    experiment.validate()
    bindings = [bind(experiment.INTENT), bind(experiment.MASTER), bind(experiment.QUAL)]
    bindings.append(bind(experiment.old.anchor_inputs.AUDIT))
    rows = []
    effects = []
    tails = []
    cohorts = []
    costs = []
    states = []
    contexts = []
    budgets = []
    solvers = []
    indexes = []
    pairs = {}
    decision_path = experiment.BASE / 'transfer-admitted.json'
    decision = read(decision_path) if decision_path.exists() else None
    if decision:
        bindings.append(bind(decision_path))
    for support, count in experiment.CASES:
        c = experiment.case(support, count)
        available = {key: read(c[key]) if c[key].exists() else None for key in ['routes', 'scores', 'gate', 'diagnostics']}
        for key, value in available.items():
            if value is not None:
                bindings.append(bind(c[key]))
        route, index, gate, diag = (available[k] for k in ['routes', 'scores', 'gate', 'diagnostics'])
        states.append(dict(support_rows=support * 1000000, reference_rows=count, registered=c['registration'].exists(), **{key: value is not None for key, value in available.items()}))
        if c['source_index'].exists():
            source = read(c['source_index'])
            bindings.append(bind(c['source_index']))
            indexes.append(dict(support_rows=support * 1000000, reference_rows=count, **{k: source[k] for k in ['nonempty_fine_cells', 'nonempty_parent_quadrants', 'nonzero_anchor_cell_pairs', 'reference_anchor_incidences', 'source_anchors_with_no_references', 'total_array_bytes', 'cpu_seconds', 'elapsed_seconds']}))
        if route:
            contexts.append(dict(support_rows=support * 1000000, reference_rows=count, selection_cpu_seconds=route['selection_cpu_seconds'], selection_wall_seconds=route['selection_wall_seconds'], forest_preparation_and_jit_seconds=route['forest_preparation_and_jit_seconds'], total_route_cpu_seconds=route['total_cpu_seconds'], total_route_wall_seconds=route['elapsed_seconds'], **{key: value['mean'] for key, value in route['context_distributions'].items()}))
        if route:
            for arm, records in route['solver'].items():
                arrays = {k: experiment.inputs.array(v) for k, v in records.items()}
                summaries = {'mean_' + k: float(v.mean()) for k, v in arrays.items()}
                defined = arrays['optional_source_gain_defined'] > 0
                retention = arrays['optional_retention_fraction']
                summaries['mean_optional_retention_fraction'] = float(retention[defined].mean()) if defined.any() else None
                solvers.append(dict(support_rows=support * 1000000, reference_rows=count, arm=arm, **summaries, optional_retention_defined_fraction=float(defined.mean())))
        if not index:
            continue
        scores = {a: read(b['path']) for a, b in index['scores'].items()}
        pairs[support, count] = scores
        base = experiment.inputs.array(scores['bulk12_replay']['arrays']['eligible_reference_count'])
        for arm in experiment.ARMS:
            score = scores[arm]
            routing = route['arms'][arm]
            data = {k: experiment.inputs.array(score['arrays'][k]) for k in ['recall', 'coverage', 'eligible_reference_count', 'requested_budget', 'actual_budget']}
            load = data['eligible_reference_count']
            requests = experiment.inputs.array(routing['request_count'])
            g = next((v for v in gate['records'] if v['arm'] == arm), None) if gate else None
            rows.append(dict(support_rows=support * 1000000, reference_rows=count, arm=arm, **dict(zip(LABELS, score['means'])), coverage=float(data['coverage'].mean()), mean_loading=float(load.mean()), p95_loading=float(np.quantile(load, 0.95)), mean_loading_ratio_to_bulk12=float(load.mean() / base.mean()), p95_loading_ratio_to_bulk12=float(np.quantile(load, 0.95) / np.quantile(base, 0.95)), maximum_per_query_loading_ratio_to_bulk12=float(np.max(load / base)), individual_loading_ratio_p95=float(np.quantile(load / base, 0.95)), individual_loading_ratio_p99=float(np.quantile(load / base, 0.99)), fraction_queries_loading_more_than_bulk12=float((load > base).mean()), mean_request_ratio_to_bulk12=float(requests.mean() / experiment.inputs.array(route['arms']['bulk12_replay']['request_count']).mean()), maximum_requests=int(requests.max()), mean_complete_original_owners=float(experiment.inputs.array(routing['complete_original_owner_count']).mean()), mean_touched_original_owners=float(experiment.inputs.array(routing['touched_original_owner_count']).mean()), mean_marked_leaves=float(experiment.inputs.array(routing['marked_leaf_count']).mean()), maximum_marked_leaves=int(experiment.inputs.array(routing['marked_leaf_count']).max()), mean_requests=float(requests.mean()), p95_requests=float(np.quantile(requests, 0.95)), mean_training_anchors_covered=float(experiment.inputs.array(routing['covered_anchor_count']).mean()), gate_passed=None if g is None else g['gate_passed'], can_authorize_transfer=arm in experiment.SOURCE_ARMS, score=index['scores'][arm]['path']))
            for j, label in enumerate(LABELS):
                exhausted = data['actual_budget'][:, j] == load
                np.testing.assert_allclose(data['recall'][exhausted, j], data['coverage'][exhausted], rtol=0, atol=2e-15)
                budgets.append(dict(support_rows=support * 1000000, reference_rows=count, arm=arm, measure=label, requested_candidates_mean=float(data['requested_budget'][:, j].mean()), actual_candidates_mean=float(data['actual_budget'][:, j].mean()), actual_candidates_p95=float(np.quantile(data['actual_budget'][:, j], 0.95)), full_loaded_union_fraction=float(exhausted.mean()), coverage_ceiling_mean=float(data['coverage'].mean()), recall_mean=float(data['recall'][:, j].mean()), exhausted_queries_recall_equals_coverage=True))
            if diag:
                d = next((v for v in diag['records'] if v['arm'] == arm))
                for v in d['inverse_budget_descriptions']:
                    record = dict(support_rows=support * 1000000, reference_rows=count, arm=arm, target_recall=v['target_recall'], attainable_fraction=v['attainable_fraction'])
                    for j, q in enumerate(v['quantile_levels']):
                        record[f'unconditional_budget_q{q}'] = v['unconditional_budget_quantiles'][j]
                        record[f'unconditional_fraction_q{q}'] = v['unconditional_fraction_quantiles'][j]
                    tails.append(record)
                for v in d['cohorts']:
                    cohorts.append(dict(support_rows=support * 1000000, reference_rows=count, arm=arm, field=v['field'], value=v['value'], queries=v['queries'], families=v['families'], coverage=v['coverage_mean'], mean_loading=v['loading_mean'], source_excess=v['source_excess_mean'], **dict(zip(LABELS, v['means'])), **{'zero_' + k: w for k, w in zip(LABELS, v['zero_fraction'])}))
        if gate:
            for v in gate['records']:
                for baseline in v['paired_recall_differences']:
                    paired = v['paired_recall_differences'][baseline]
                    for j, label in enumerate(LABELS):
                        effects.append(dict(scope='within-cell', support_rows=support * 1000000, reference_rows=count, candidate=v['arm'], control=baseline, measure=label, difference=paired['mean'][j], ci95_low=paired['ci95'][0][j], ci95_high=paired['ci95'][1][j]))
    for count in [1000000, 4000000]:
        if not all(((support, count) in pairs for support in [2, 4])):
            continue
        groups = experiment.inputs.array(read(ROOT / 'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
        for arm in experiment.ARMS:
            low, high = (pairs[s, count][arm] for s in [2, 4])
            for key in ['query_ids_sha256', 'reference_ids_set_sha256']:
                assert low['identity'][key] == high['identity'][key]
            paired = family_summary(experiment.inputs.array(high['arrays']['recall']) - experiment.inputs.array(low['arrays']['recall']), groups)
            for j, label in enumerate(LABELS):
                effects.append(dict(scope='support2m-to4m', support_rows=4000000, reference_rows=count, candidate=arm, control=arm, measure=label, difference=paired['mean'][j], ci95_low=paired['ci95'][0][j], ci95_high=paired['ci95'][1][j]))
    for p in sorted((ROOT / 'jobs').glob('r56-*/receipt.json')):
        r = read(p)
        bindings.append(bind(p))
        costs.append(dict(id=p.parent.name, status=r['status'], wall_seconds=r['wall_seconds'], charged_cpu_seconds=r['charged_cpu_seconds'], gpu_stage_seconds=r['gpu_stage_seconds'], receipt=str(p)))
    tables = {}
    for key, records in [('metrics', rows), ('effects', effects), ('inverse-budgets', tails), ('cohorts', cohorts), ('costs', costs), ('local-context', contexts), ('candidate-budgets', budgets), ('solver-work', solvers), ('source-index', indexes)]:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(dict.fromkeys((k for r in records for k in r))) or ['status'])
        w.writeheader()
        w.writerows(records)
        p = ROOT / 'delivery' / ('source-stopping-' + key + '.csv')
        p.write_text(buf.getvalue())
        tables[key] = bind(p)
    return dict(rows=rows, effects=effects, tails=tails, cohorts=cohorts, costs=costs, states=states, contexts=contexts, budgets=budgets, solvers=solvers, indexes=indexes, pairs=pairs, bindings=bindings, tables=tables, decision=decision)

def run():
    data = collect()
    delivery = ROOT / 'delivery'
    rows = data['rows']
    effects = data['effects']
    groups = experiment.inputs.array(read(ROOT / 'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    tails = []
    for (support, count), scores in data['pairs'].items():
        kernel = experiment.inputs.array(scores['distance_kernel']['arrays']['recall'])
        for arm, score in scores.items():
            value = experiment.inputs.array(score['arrays']['recall'])
            for j, label in enumerate(LABELS):
                quantiles = np.quantile(value[:, j], [0.05, 0.5, 0.95])
                tails.append(dict(support_rows=support * 1000000, reference_rows=count, arm=arm, measure=label, zero_fraction=float((value[:, j] == 0).mean()), p05=float(quantiles[0]), median=float(quantiles[1]), p95=float(quantiles[2])))
            if arm not in experiment.SOURCE_ARMS:
                continue
            paired = family_summary(value - kernel, groups)
            for j, label in enumerate(LABELS):
                effects.append(dict(scope='within-cell', support_rows=support * 1000000, reference_rows=count, candidate=arm, control='distance_kernel', measure=label, difference=paired['mean'][j], ci95_low=paired['ci95'][0][j], ci95_high=paired['ci95'][1][j]))
    for name, records in [('effects', effects), ('query-tails', tails)]:
        path = delivery / f'source-stopping-{name}.csv'
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys((k for r in records for k in r))) or ['status'])
            writer.writeheader()
            writer.writerows(records)
        data['tables'][name] = bind(path)
    figures = []
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        colors = {'distance_kernel': '#777777', 'fixed_cap5': '#cf7635', 'fixed_cap6': '#b7a02b', 'optional_mass095': '#7c5290', 'optional_mass098': '#4263a0'}
        counts = sorted(set((r['reference_rows'] for r in rows)))
        fig, axes = plt.subplots(1, len(counts), figsize=(6 * len(counts), 5.4), squeeze=False)
        for r in rows:
            if r['arm'] not in colors:
                continue
            ax = axes[0, counts.index(r['reference_rows'])]
            baseline = next((v for v in rows if v['support_rows'] == r['support_rows'] and v['reference_rows'] == r['reference_rows'] and (v['arm'] == 'posterior_tau2_replay')))
            x = r['mean_request_ratio_to_bulk12']
            y = 100 * (r['FFR 1%'] - baseline['FFR 1%'])
            marker = 'o' if r['support_rows'] == 2000000 else '^'
            ax.scatter(x, y, color=colors[r['arm']], marker=marker, s=55, zorder=3)
            if r['arm'] in experiment.SOURCE_ARMS and r['gate_passed'] is False:
                ax.scatter(x, y, facecolors='none', edgecolors='#a32323', marker=marker, s=125, lw=1.1, zorder=4)
            e = next((v for v in effects if v['scope'] == 'within-cell' and v['support_rows'] == r['support_rows'] and (v['reference_rows'] == r['reference_rows']) and (v['candidate'] == r['arm']) and (v['control'] == 'posterior_tau2_replay') and (v['measure'] == 'FFR 1%')), None)
            if e:
                ax.vlines(x, 100 * e['ci95_low'], 100 * e['ci95_high'], color=colors[r['arm']], lw=1)
        for ax, n in zip(axes[0], counts):
            ax.axhline(0.1, ls=':', color='.45')
            ax.axhline(0, color='.7', lw=0.7)
            ax.axvline(2, ls=':', color='.45')
            ax.set(title=f'{n // 1000000}M references', xlabel='Mean requests / bulk12', ylabel='FFR1 gain over tau2 (percentage points)')
            ax.grid(alpha=0.15)
        fig.suptitle('Fixed caps and optional-mass stopping', fontsize=14)
        fig.legend(handles=[Line2D([], [], marker='o', ls='', color=c, label=a) for a, c in colors.items()], loc='upper center', bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False, fontsize=9)
        fig.text(0.08, 0.025, 'Circles: 2M support; triangles: 4M. Red outline: a frozen gate fails.\nIntervals are pointwise query-family intervals; all six retrieval guards remain active.', fontsize=9)
        fig.subplots_adjust(top=0.73, bottom=0.24, left=0.13 if len(counts) == 1 else 0.08, right=0.98, wspace=0.28)
        for suffix in ['png', 'svg']:
            path = delivery / f'source-stopping-routing.{suffix}'
            fig.savefig(path, dpi=170)
            figures.append(bind(path))
        plt.close(fig)
    complete = sum((v['gate'] for v in data['states']))
    decision = data['decision']
    initial = experiment.case(*experiment.CASES[0])
    headline = 'The initial screen is running; no new policy has been accepted.'
    if decision:
        if decision['transfer_admitted']:
            headline = f'The initial gate passes for {', '.join(decision['passing_candidates'])}. The frozen rule admits all four new policies and all five controls to every matched cell; {complete} of four cell readouts are complete.'
        else:
            headline = 'All four new policies fail the initial screen. The frozen rule closes this round without transfer to the other three cells.'
    if complete == 4:
        passed = {a: sum((bool(r['gate_passed']) for r in rows if r['arm'] == a)) for a in experiment.SOURCE_ARMS}
        headline = 'All four matched cells are complete. Gates passed: ' + ', '.join((f'{a}: {n}/4' for a, n in passed.items())) + '.'
    headline += ' The preregistered primary was the 98% policy; the 95% policy was a separately frozen secondary.'
    lines = ['# Fixed caps and optional-mass stopping', '', headline, '']
    if figures:
        lines += ['![Request cost and paired FFR1 gain](source-stopping-routing.png)', '']
    lines += ['| Support / refs | Policy | FFR1 | Gain over tau2, pp [95% interval] | Request ratio | Point ratio | Gate |', '|---|---|---:|---:|---:|---:|---|']
    for r in rows:
        e = next((v for v in effects if v['scope'] == 'within-cell' and v['support_rows'] == r['support_rows'] and (v['reference_rows'] == r['reference_rows']) and (v['candidate'] == r['arm']) and (v['control'] == 'posterior_tau2_replay') and (v['measure'] == 'FFR 1%')), None)
        delta = '—' if e is None else f'{100 * e['difference']:+.4f} [{100 * e['ci95_low']:+.4f}, {100 * e['ci95_high']:+.4f}]'
        state = 'pending' if r['gate_passed'] is None else 'pass' if r['gate_passed'] else 'fail'
        if r['arm'] not in experiment.SOURCE_ARMS:
            state += ' (control)'
        lines.append(f'| {r['support_rows'] // 1000000}M / {r['reference_rows'] // 1000000}M | {r['arm']} | {100 * r['FFR 1%']:.4f}% | {delta} | {r['mean_request_ratio_to_bulk12']:.4f} | {r['mean_loading_ratio_to_bulk12']:.4f} | {state} |')
    lines += ['', 'The four policies reuse the frozen distance-kernel predictor and the qualified R55 candidate pool. Fixed caps of five and six requests choose the highest predicted-mass feasible union. The adaptive policies choose the fewest actual requests whose union retains at least 95% or 98% of the largest attainable predicted optional-neighbor mass. Mandatory-owner mass is subtracted before forming this target. Ties prefer higher predicted mass, fewer loaded points, then lexicographic leaf IDs. All policies keep each query within its original bulk12 point cap and at most eight requests.', '', 'The shared pool comes from 30 payload prices and explicit optional request-count states. Request optimization is exact within each priced owner-forest problem; the finite payload-price envelope remains a heuristic for the joint constrained optimum. Fixed caps use conservative owner-forest counts for DP proposals. Adaptive stopping compares their actual canonical covers, which may merge across owners. The predicted retention target is not a guarantee about true neighbor recall, and no cross-query budget sharing or calibration is used.', '', 'The unusual connection is input-dependent stopping in [Graves’s Adaptive Computation Time](https://arxiv.org/abs/1603.08983). We use a fixed source-mass threshold to choose per-query tile requests. There is no learned halting probability, recurrent network or ACT training procedure here; its reported accuracy does not transfer to this selector.', '', 'All six retrieval budgets, coverage, actual versus requested candidates, exhausted-union identities, inverse budgets, query tails and cohorts remain visible in the exports. The candidate denominator is the full reference set after self exclusion; clipped candidate requests do not redefine FFR. The gates require FFR1 gains over both fine075 and tau2, paired lower bounds, guards on all five other budgets, the original point cap, a mean request ratio no greater than 2.0, and at most eight requests per query. Passing controls cannot authorize a scale-up.', '', 'Coordinates, hierarchy, ownership and reference density are unchanged. Parent density, shape and tissue measurements remain bound through each gate receipt. The predictor itself is unchanged, so its Brier, cross-entropy and unsupported-mass evidence is inherited from the [reconstruction round](reconstruction-routing.md); this round tests selection, not calibration.', '', 'These are repeated experiments on public development queries. Paired intervals are pointwise query-family intervals without correction for adaptive selection, multiplicity, optimizer seeds or dataset choice. A source objective improvement is not evidence of a retrieval improvement.', '', 'Routing costs cover the four new policies jointly, including shared predictor reconstruction and request optimization. The five original controls are reused by verified bindings; their prior costs, source lookup, kernel weight preparation and reference fitting remain separate. Scoring cost is evaluator work, not user-facing retrieval latency. Optional-retention ratios are undefined when attainable optional mass is zero; means exclude those cases and report their defined fraction. The cover-evaluation counter is cumulative shared work in the frozen policy order, not isolated-policy cost.', '']
    if data['contexts']:
        lines += ['| Support / refs | Incremental route wall, s | Route process CPU, s | Shared selection CPU, s | Preparation/JIT, s |', '|---|---:|---:|---:|---:|']
        for r in data['contexts']:
            lines.append(f'| {r['support_rows'] // 1000000}M / {r['reference_rows'] // 1000000}M | {r['total_route_wall_seconds']:.3f} | {r['total_route_cpu_seconds']:.3f} | {r['selection_cpu_seconds']:.3f} | {r['forest_preparation_and_jit_seconds']:.3f} |')
        lines.append('')
    lines += ['Qualification checks 256 finite-pool policy choices against independent oracles, 256 reverse-order cases, 12 exact replays of the frozen R55 pool maximum, 48 owner/payload/retention checks, a complete synthetic route publisher, 27 exact serial/reverse/single/spawned score comparisons, nine self-exclusion cases, five control replays, both transfer branches and 18 virtual bounded jobs. The first full qualification attempt passed before actual new candidate outcomes were opened.', '', '[Frozen intent](../registrations/round56-source-stopping-intent-v1.json) · [Qualification](../reports/source-stopping-routing-qualification-v1.json) · [Registration](../registrations/round56-source-stopping-routing-v1.json)', '']
    for name, b in data['tables'].items():
        lines.append(f'[{name}]({Path(b['path']).name})')
    path = delivery / 'source-stopping-routing.md'
    path.write_text('\n'.join(lines) + '\n')
    write(ROOT / 'reports/source-stopping-delivery-latest.json', dict(status='complete', source=bind(__file__), document=bind(path), tables=data['tables'], figures=figures, input_bindings=data['bindings'], retrieval_rows=len(rows), completed_cell_gates=complete, updated_utc=now()))
    print('R56 delivery', len(rows), 'retrieval rows;', complete, 'cell gates', flush=True)
if __name__ == '__main__':
    run()
