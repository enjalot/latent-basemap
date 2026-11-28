"""Full fixed-blend evidence at1M references, including population interactions."""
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
from hierarchy_wide_report import costs as reused_costs
from backbone_wide_blend import PREFIX, INTENT, NREF, NQ, BUDGETS, SEED, columns, contrasts, bytes_guard
from backbone_static_blend import ALPHAS, CONTROLS, label


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    a.bind(H/INTENT); intent = read(H/INTENT)
    root, summary = a.stage(PREFIX+'evaluation-v1')
    for stage in intent['dependencies']: a.stage(stage)
    assert {(r['name'], r['dimension']) for r in summary['cases']} == {(n, d) for n in intent['panels'] for d in [2, 3]}
    rows, groups, macros, means, costs, diagnostics = [], [], [], [], [], []
    labels = [label(v) for v in ALPHAS]+CONTROLS
    for case in summary['cases']:
        guard(); name, d = case['name'], case['dimension']; key = f'{name}-{d}d'; folder = root/key
        a.bind(folder/'complete.json', case['receipt_sha256']); r = a.receipt(folder); walk_witnesses(r)
        for p, digest in r['bindings'].items(): a.bind(p, digest)
        scores = {lab: a.array(folder, lab+'-recall.f64.npy') for lab in labels}
        narrow = {lab: a.array(H/'backbone-static-blend-evaluation-v1'/key, lab+'-recall.f64.npy') for lab in labels}
        delta = contrasts(scores, narrow); close(delta, a.array(folder, 'query-delta.f64.npy'))
        assert r['inference']['bootstrap']['family_size'] == 56 and r['inference']['bootstrap']['seed'] == SEED
        check = family_audit(delta, r['inference']['contrasts'], a.array(folder, 'paired-bootstrap-delta.f64.npy'), SEED)
        prefix = {'study': 'backbone_wide_blend', 'representation': name, 'dimension': d}
        for c in r['inference']['contrasts']:
            lo, hi = c['conditional_family_adjusted95_interval']
            rows.append({**prefix, **{f: c.get(f, '') for f in FIELDS}, 'delta_pp': 100*c['delta'],
                'CI_low_pp': 100*lo, 'CI_high_pp': 100*hi, 'family_size': 56,
                'interval_sign': 'positive' if lo > 2e-13 else 'negative' if hi < -2e-13 else 'crosses_zero'})
        cr, mr = cohort_audit(name, key, r['inference'], delta, columns(), a.bindings)
        groups.extend({**prefix, **x} for x in cr); macros.extend({**prefix, **x} for x in mr)
        extension = a.receipt(H/'hierarchy-wide-extension-evaluation-v2'/key)
        inherited = {x['arm']: x for x in reused_costs(a, name, d, extension)}
        for lab, values in scores.items():
            for j, b in enumerate(BUDGETS):
                mean = math.fsum(values[:, j])/NQ; close(mean, r['means'][lab][j])
                means.append({**prefix, 'arm': lab, 'budget': b, 'recall_percent': 100*mean})
            assert np.all(np.diff(values, axis=1) >= -1e-13)
            blend = lab not in CONTROLS
            cost = dict(inherited['backbone_fine15' if blend else lab])
            cost.update(**prefix, arm=lab, reference_coordinate_route_bytes=NREF*d*4,
                query_coordinate_route_bytes=NQ*d*4, final_coordinate_levels=1,
                additional_composition_seconds=r['arms'][lab]['composition_seconds'] if blend else 0.,
                additional_scoring_seconds=r['arms'][lab]['scoring_seconds'] if blend else 0.,
                new_fit_calls=0, new_source_search_calls=0, new_placement_calls=0,
                scope='Inherited full fit/support/source/placement work is charged to each recipe; two required placement passes and both supports for blends. Only composition/scoring is newly executed. One FP32 static coordinate payload. Shared-host call sums are not end-to-end deployment time; payload excludes embeddings/indexes/IDs/metadata. Main262K andwide1M truth populations differ.')
            assert cost['query_placement_passes'] == (2 if blend else 1)
            costs.append(cost)
        assert r['old_prefix_and_all_query_coordinates_bitexact'] and r['zero_coordinate_and_score_replay_bitexact']
        diagnostics.append({**prefix, 'query_loss_fraction_by_contrast': np.mean(delta < -1e-13, axis=0).tolist(),
            'query_gain_fraction_by_contrast': np.mean(delta > 1e-13, axis=0).tolist(),
            'query_delta_quantiles_by_contrast': np.quantile(delta, [0, .05, .5, .95, 1], axis=0).tolist(),
            'old_prefix_and_query_coordinates_bitexact': True, 'zero_endpoint_replay_bitexact': True,
            'all_static_scores_monotone': True, 'arms': r['arms'], 'arithmetic_audit': check})
    assert len(rows) == 448 and len(costs) == 48
    for filename, values in [('all-fixed-contrasts.csv', rows), ('all-cohort-results.csv', groups),
        ('cohort-macro-and-worst.csv', macros), ('all-primary-score-means.csv', means), ('recipe-costs.csv', costs)]: export(out/filename, values)
    write(out/'case-diagnostics.json', diagnostics)
    CONFIG['backbone_wide_blend'] = (PREFIX+'evaluation-v1', INTENT, 56, SEED)
    figures = plots(out, 'backbone_wide_blend', intent['panels'], columns(), rows, NREF)
    grouped = collections.defaultdict(list)
    for row in rows: grouped[(view_key(row), row['budget'])].append(row)
    totals = [{'comparison': list(v), 'budget': b, 'cases': len(rs),
        'interval_sign_counts': dict(collections.Counter(x['interval_sign'] for x in rs)),
        'delta_pp_range': [min(x['delta_pp'] for x in rs), max(x['delta_pp'] for x in rs)]} for (v, b), rs in grouped.items()]
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'cases': 8, 'contrasts': 448, 'cohort_rows': len(groups), 'macro_worst_rows': len(macros), 'cost_rows': 48,
        'groups': totals, 'figures': figures, 'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'),
        'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png', '.svg'] or p.name == 'case-diagnostics.json'},
        'artifact_bytes': bytes_guard(), 'fresh_roles_closed': True, 'automatic_recipe_selection': False,
        'scope': intent['interpretation_limits']})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
