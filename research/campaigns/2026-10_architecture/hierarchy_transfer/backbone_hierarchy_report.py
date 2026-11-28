"""Complete fixed comparisons, independently recovered costs, and all cohorts."""
import collections
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from audit_validation_preparation import Audit, close
from report_policy_comparisons import CONFIG, FIELDS, family_audit, cohort_audit, plots, view_key, walk_witnesses
from report_metric import export
from backbone_hierarchy_math import PART, PREFIX, SEED, BUDGETS, CORE, columns, contrasts, bytes_guard


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    ip = H/'backbone-hierarchy-intent-v1.json'; a.bind(ip); intent = read(ip)
    root, summary = a.stage(PREFIX+'evaluation-v1')
    for phase in ['parents', 'source', 'maps', 'flat']: a.stage(PREFIX+phase+'-v1')
    assert len(summary['cases']) == 16
    assert {(c['name'], c['dimension']) for c in summary['cases']} == {(n, d) for n in intent['panels'] for d in [2, 3]}
    rows, cohorts, macro, means, costs, diagnostics = [], [], [], [], [], []
    for entry in summary['cases']:
        guard(); name, d = entry['name'], entry['dimension']; case = f'{name}-{d}d'; folder = root/case
        a.bind(folder/'complete.json', entry['receipt_sha256']); r = a.receipt(folder); walk_witnesses(r)
        inf = r['inference']; assert inf['bootstrap']['draws'] == 20000 and inf['bootstrap']['family_size'] == 11
        assert inf['bootstrap']['seed'] == SEED
        scores = {label: a.array(folder, f'{label}-recall.f64.npy') for label in ['fine263', 'fine200', 'flat263_long', 'flat413_long', 'backbone_fine15']}
        np.testing.assert_array_equal(scores['backbone_fine15'][:, 1:], scores['flat263_long'][:, 1:])
        np.testing.assert_array_equal(scores['backbone_fine15'][:, 0], scores['fine263'][:, 0])
        delta = contrasts(scores); close(delta, a.array(folder, 'query-delta.f64.npy'))
        check = family_audit(delta, inf['contrasts'], a.array(folder, 'paired-bootstrap-delta.f64.npy'), SEED)
        prefix = {'study': 'backbone_hierarchy', 'representation': name, 'dimension': d}
        for c in inf['contrasts']:
            lo, hi = c['conditional_family_adjusted95_interval']
            rows.append({**prefix, **{f: c.get(f, '') for f in FIELDS}, 'delta_pp': 100*c['delta'],
                'CI_low_pp': 100*lo, 'CI_high_pp': 100*hi, 'family_size': 11,
                'interval_sign': 'positive' if lo > 2e-13 else 'negative' if hi < -2e-13 else 'crosses_zero'})
        groups, summaries = cohort_audit(name, case, inf, delta, columns(), a.bindings)
        cohorts.extend({**prefix, **x} for x in groups); macro.extend({**prefix, **x} for x in summaries)
        for label, values in scores.items():
            bs = [15, 250] if label.startswith('fine') else BUDGETS
            for j, b in enumerate(bs):
                mean = math.fsum(values[:, j])/2048
                close(mean, r['means'][label][j]); means.append({**prefix, 'arm': label, 'budget': b, 'recall_percent': 100*mean})
        transition = np.diff(scores['backbone_fine15'], axis=1)
        close(r['policy_nonmonotone_query_fraction'], np.mean(np.any(transition < -1e-13, axis=1)))
        for j, tr in enumerate(r['transitions']):
            close(tr['loss_fraction'], np.mean(transition[:, j] < -1e-13)); close(tr['mean_delta'], transition[:, j].mean())
            close(tr['quantiles'], np.quantile(transition[:, j], [0, .05, .5, .95, 1]))
        for role in ['query', 'reference']:
            close(r['geometry_transition'][role+'_shift_quantiles'],
                  np.quantile(a.array(folder, role+'-transition-shift.f64.npy'), [0, .1, .5, .9, .95, 1]))
        source = H/(PREFIX+'source-v1')/case; sr = a.receipt(source)
        for p in source.rglob('complete.json'): walk_witnesses(a.receipt(p.parent))
        local = a.receipt(H/(PREFIX+'maps-v1')/case/PART)
        large = a.receipt(H/'large-maps-v1'/case)
        flat = a.receipt(H/(PREFIX+'flat-v1')/case)
        oldstage = 'hierarchy-duration-maps-v1' if name in CORE else 'long-local-transfer-maps-v1'
        oldlocal = a.receipt(H/oldstage/case/'parent200_local100')
        for label, fits, expected, levels, local_search in [
            ('backbone_fine15', [large['fits']['flat263long']]+[v['fit'] for v in local['fits']], 413, 2, sr['seconds']),
            ('flat413_long', [flat['fit']], 413, 1, 0.),
            ('flat263_long', [large['fits']['flat263long']], 263, 1, 0.),
            ('parent200_local100', [large['fits']['coarse200']]+[v['fit'] for v in oldlocal['fits']], 350, 2, None)]:
            work = sum(f['row_epochs'] for f in fits); assert work == expected*262144
            costs.append({**prefix, 'arm': label, 'training_row_epochs': work, 'fit_nodes_counted_once': len(fits),
                'CSR_schedule_checks': sum(f['epochs']*f['directed_edges_after_pruning'] for f in fits),
                'sum_recorded_fit_call_seconds': math.fsum(f['seconds'] for f in fits), 'local_source_call_seconds': local_search,
                'query_placement_passes': levels, 'support_coordinate_bytes': (262144+(393216 if levels == 2 else 0))*d*4,
                'reference_coordinate_route_bytes': 262144*(levels*d*4+(levels == 2)),
                'scope': 'Row-epochs are matched only for backbone/flat413. Different edges,search and projection work. Shared global source/roles/profile costs are bound dependencies,not zero. Times are observed call sums,not isolated end-to-end runtime. Payload excludes IDs,embeddings,indexes andmetadata.'})
        diagnostics.append({**prefix, 'query_loss_fraction_by_contrast': np.mean(delta < -1e-13, axis=0).tolist(),
            'query_gain_fraction_by_contrast': np.mean(delta > 1e-13, axis=0).tolist(),
            'query_delta_quantiles_by_contrast': np.quantile(delta, [0, .05, .5, .95, 1], axis=0).tolist(),
            'broad_policy_identity_with_flat263': True, 'mean_source_route_coverage': r['mean_source_route_coverage'],
            'nonmonotone_policy_query_fraction': r['policy_nonmonotone_query_fraction'],
            'transitions': r['transitions'], 'geometry_transition': r['geometry_transition'], 'arithmetic_audit': check})
    assert len(rows) == 176 and len(costs) == 64
    for filename, values in [('all-fixed-contrasts.csv', rows), ('all-cohort-results.csv', cohorts),
        ('cohort-macro-and-worst.csv', macro), ('all-primary-score-means.csv', means), ('recipe-costs.csv', costs)]: export(out/filename, values)
    write(out/'case-diagnostics.json', diagnostics)
    # Only the display formatter needs this local metadata entry. No numerical
    # policy or original report configuration is changed on disk.
    CONFIG['backbone_hierarchy'] = (PREFIX+'evaluation-v1', ip.name, 11, SEED)
    figures = plots(out, 'backbone_hierarchy', intent['panels'], columns(), rows, 262144)
    grouped = collections.defaultdict(list)
    for row in rows: grouped[(view_key(row), row['budget'])].append(row)
    totals = [{'comparison': list(v), 'budget': b, 'cases': len(rs),
        'interval_sign_counts': dict(collections.Counter(x['interval_sign'] for x in rs)),
        'delta_pp_range': [min(x['delta_pp'] for x in rs), max(x['delta_pp'] for x in rs)]} for (v, b), rs in grouped.items()]
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'cases': 16, 'contrasts': 176, 'cohort_rows': len(cohorts), 'macro_worst_rows': len(macro), 'cost_rows': 64,
        'groups': totals, 'figures': figures, 'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'),
        'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png', '.svg'] or p.name == 'case-diagnostics.json'},
        'artifact_bytes': bytes_guard(), 'fresh_roles_closed': True, 'automatic_recipe_selection': False,
        'scope': intent['interpretation_limits']})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
