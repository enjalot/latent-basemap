"""All fixed static-blend contrasts, cohort results, costs and figures."""
import collections
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from audit_validation_preparation import Audit, close
from report_policy_comparisons import CONFIG, FIELDS, family_audit, cohort_audit, plots, view_key, walk_witnesses
from report_metric import export
from backbone_static_blend import PREFIX, INTENT, BUDGETS, ALPHAS, CONTROLS, SEED, label, columns, contrasts, bytes_guard


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    a.bind(H/INTENT); intent = read(H/INTENT)
    root, summary = a.stage(PREFIX+'evaluation-v1'); a.stage('backbone-hierarchy-audit-v1')
    assert len(summary['cases']) == 16
    rows, groups, macros, means, costs, diagnostics = [], [], [], [], [], []
    for case in summary['cases']:
        guard(); name, d = case['name'], case['dimension']; key = f'{name}-{d}d'; folder = root/key
        a.bind(folder/'complete.json', case['receipt_sha256']); r = a.receipt(folder); walk_witnesses(r)
        scores = {lab: a.array(folder, lab+'-recall.f64.npy') for lab in [label(v) for v in ALPHAS]+CONTROLS}
        delta = contrasts(scores); close(delta, a.array(folder, 'query-delta.f64.npy'))
        assert r['inference']['bootstrap']['family_size'] == 32 and r['inference']['bootstrap']['seed'] == SEED
        check = family_audit(delta, r['inference']['contrasts'], a.array(folder, 'paired-bootstrap-delta.f64.npy'), SEED)
        prefix = {'study': 'backbone_static_blend', 'representation': name, 'dimension': d}
        for c in r['inference']['contrasts']:
            lo, hi = c['conditional_family_adjusted95_interval']
            rows.append({**prefix, **{f: c.get(f, '') for f in FIELDS}, 'delta_pp': 100*c['delta'],
                'CI_low_pp': 100*lo, 'CI_high_pp': 100*hi, 'family_size': 32,
                'interval_sign': 'positive' if lo > 2e-13 else 'negative' if hi < -2e-13 else 'crosses_zero'})
        cr, mr = cohort_audit(name, key, r['inference'], delta, columns(), a.bindings)
        groups.extend({**prefix, **x} for x in cr); macros.extend({**prefix, **x} for x in mr)
        large = a.receipt(H/'large-maps-v1'/key)
        local = a.receipt(H/'backbone-hierarchy-maps-v1'/key/'parent263_local100')
        flat = a.receipt(H/'backbone-hierarchy-flat-v1'/key)
        source = a.receipt(H/'backbone-hierarchy-source-v1'/key)
        large_eval = a.receipt(H/'large-evaluation-v1'/key); backbone_eval = a.receipt(H/'backbone-hierarchy-evaluation-v1'/key)
        for lab, values in scores.items():
            is_blend = lab not in CONTROLS
            nodes = ([large['fits']['flat263long']]+[x['fit'] for x in local['fits']] if is_blend else
                     [flat['fit']] if lab == 'flat413_long' else [large['fits']['flat263long']])
            work = sum(n['row_epochs'] for n in nodes)
            assert work == (263 if lab == 'flat263_long' else 413)*262144
            for j, b in enumerate(BUDGETS):
                mean = math.fsum(values[:, j])/2048; close(mean, r['means'][lab][j])
                means.append({**prefix, 'arm': lab, 'budget': b, 'recall_percent': 100*mean})
            assert np.all(np.diff(values, axis=1) >= -1e-13)
            costs.append({**prefix, 'arm': lab, 'training_row_epochs': work, 'fit_nodes_counted_once': len(nodes),
                'CSR_schedule_checks': sum(n['epochs']*n['directed_edges_after_pruning'] for n in nodes),
                'sum_recorded_fit_call_seconds': math.fsum(n['seconds'] for n in nodes),
                'local_source_call_seconds': source['seconds'] if is_blend else 0.,
                'query_placement_passes': 2 if is_blend else 1,
                'observed_panel_projection_call_seconds': (large_eval['maps']['flat263-long']['projection_seconds']+
                    backbone_eval['fine_projection_seconds'] if is_blend else backbone_eval['flat_projection_seconds'] if lab == 'flat413_long'
                    else large_eval['maps']['flat263-long']['projection_seconds']),
                'support_coordinate_bytes': sum(n['rows'] for n in nodes)*d*4,
                'reference_coordinate_route_bytes': 262144*d*4, 'final_coordinate_levels': 1,
                'scope': 'Exact FP32 static coordinate payload; serving keeps both fit supports, neighbor search and routing for blends. Shared source/preparation costs remain bound dependencies. Call sums are not isolated end-to-end wall time. Rowepochs match flat413; graph edges and placement work differ.'})
        diagnostics.append({**prefix, 'query_loss_fraction_by_contrast': np.mean(delta < -1e-13, axis=0).tolist(),
            'query_gain_fraction_by_contrast': np.mean(delta > 1e-13, axis=0).tolist(),
            'query_delta_quantiles_by_contrast': np.quantile(delta, [0, .05, .5, .95, 1], axis=0).tolist(),
            'zero_endpoint_replay_bitexact': r['zero_coordinate_and_score_replay_bitexact'], 'all_static_scores_monotone': True,
            'arms': r['arms'], 'arithmetic_audit': check})
    assert len(rows) == 512 and len(costs) == 96
    for filename, values in [('all-fixed-contrasts.csv', rows), ('all-cohort-results.csv', groups),
        ('cohort-macro-and-worst.csv', macros), ('all-primary-score-means.csv', means), ('recipe-costs.csv', costs)]: export(out/filename, values)
    write(out/'case-diagnostics.json', diagnostics)
    CONFIG['backbone_static_blend'] = (PREFIX+'evaluation-v1', INTENT, 32, SEED)
    figures = plots(out, 'backbone_static_blend', intent['panels'], columns(), rows, 262144)
    grouped = collections.defaultdict(list)
    for row in rows: grouped[(view_key(row), row['budget'])].append(row)
    totals = [{'comparison': list(v), 'budget': b, 'cases': len(rs),
        'interval_sign_counts': dict(collections.Counter(x['interval_sign'] for x in rs)),
        'delta_pp_range': [min(x['delta_pp'] for x in rs), max(x['delta_pp'] for x in rs)]} for (v, b), rs in grouped.items()]
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'cases': 16, 'contrasts': 512, 'cohort_rows': len(groups), 'macro_worst_rows': len(macros), 'cost_rows': 96,
        'groups': totals, 'figures': figures, 'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'),
        'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png', '.svg'] or p.name == 'case-diagnostics.json'},
        'artifact_bytes': bytes_guard(), 'fresh_roles_closed': True, 'automatic_recipe_selection': False,
        'scope': intent['interpretation_limits']})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
