"""Audit all 20 fixed scale-extension contrasts, cohorts, transitions and costs."""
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
from hierarchy_wide_math import PREFIX, INTENT, BUDGETS, SEED, CORE, columns, contrasts, bytes_guard
from fresh_wide_math import NREF, NQ


def costs(a, name, d, evaluation):
    case = f'{name}-{d}d'; large = a.receipt(H/'large-maps-v1'/case)
    local33 = a.receipt(H/'scaled-local-maps-v1'/case/'parent200_local33')
    local100 = a.receipt(H/'hierarchy-duration-maps-v1'/case/'parent200_local100')
    backbone = a.receipt(H/'backbone-hierarchy-maps-v1'/case/'parent263_local100')
    flat = a.receipt(H/'backbone-hierarchy-flat-v1'/case)
    parent200, parent263 = large['fits']['coarse200'], large['fits']['flat263long']
    configs = [('mature_fine15', [parent200]+[v['fit'] for v in local33['fits']], 65404928, 'coarse200', 'large_coarse200', 'parent200_local33', 'fine200short'),
        ('long_local_fine15', [parent200]+[v['fit'] for v in local100['fits']], 91750400, 'coarse200', 'large_coarse200', 'parent200_local33', 'fine200long'),
        ('backbone_fine15', [parent263]+[v['fit'] for v in backbone['fits']], 108265472, 'flat263-long', 'large_flat263long', 'parent263_local100', 'fine263long'),
        ('flat263_long', [parent263], 68943872, 'flat263-long', 'large_flat263long', None, None),
        ('flat413_long', [flat['fit']], 108265472, 'flat413-long', None, None, None)]
    narrow = a.receipt(H/'large-evaluation-v1'/case); wide = a.receipt(H/'wide-evaluation-v2'/case)
    mainbackbone = a.receipt(H/'backbone-hierarchy-evaluation-v1'/case)
    mainlong = a.receipt(H/'hierarchy-duration-evaluation-v1'/case)
    mature = a.receipt(H/'scaled-evaluation-v1'/case/'parent200_local33')
    mature_wide = a.receipt(H/'scaled-wide-evaluation-v2'/case/'parent200_local33')
    sourceglobal = a.receipt(H/'wide-source-v2'/name)
    oldglobal = a.receipt(H/'large-source-search-v1'/name)
    records = []
    for label, nodes, expected, oldparent, wideparent, part, fine in configs:
        work = sum(v['row_epochs'] for v in nodes); assert work == expected
        assert all(v['row_epochs'] == v['rows']*v['epochs'] for v in nodes)
        levels = 2 if part else 1
        if label == 'flat413_long':
            old_parent_seconds = mainbackbone['flat_projection_seconds']
            extra_parent_seconds = evaluation['flat_checks']['projection_seconds']
        else:
            old_parent_seconds = narrow['maps'][oldparent]['projection_seconds']
            extra_parent_seconds = wide['global_checks'][wideparent]['extra_projection_seconds']
        old_fine_seconds = extra_fine_seconds = old_local_search = extra_local_search = 0.
        if part:
            src = H/('backbone-hierarchy-source-v1' if fine == 'fine263long' else 'scaled-local-source-v1')/case/part
            extra = H/(PREFIX+'source-v2' if fine == 'fine263long' else 'scaled-wide-source-v1')/case/part
            oldsr, newsr = a.receipt(src), a.receipt(extra)
            for p in list(src.rglob('complete.json'))+list(extra.rglob('complete.json')): walk_witnesses(a.receipt(p.parent))
            old_local_search = math.fsum(x['seconds'] for x in oldsr['windows'])
            extra_local_search = math.fsum(x['seconds'] for x in newsr['windows'])
            if fine == 'fine200short':
                old_fine_seconds = mature['placement_seconds']; extra_fine_seconds = mature_wide['extra_projection_seconds']
            elif fine == 'fine200long':
                old_fine_seconds = mainlong['cells']['parent200_local100']['incremental_projection_seconds']
                extra_fine_seconds = a.receipt(H/(PREFIX+'evaluation-v2')/case/fine)['projection_seconds']
            else:
                old_fine_seconds = mainbackbone['fine_projection_seconds']
                extra_fine_seconds = a.receipt(H/(PREFIX+'evaluation-v2')/case/fine)['projection_seconds']
        records.append({'representation': name, 'dimension': d, 'arm': label, 'training_row_epochs': work,
            'fit_nodes_counted_once': len(nodes), 'CSR_schedule_checks': sum(v['directed_edges_after_pruning']*v['epochs'] for v in nodes),
            'sum_recorded_fit_call_seconds': math.fsum(v['seconds'] for v in nodes),
            'support_coordinate_bytes': (262144+(393216 if part else 0))*d*4,
            'reference_coordinate_route_bytes': NREF*(levels*d*4+bool(part)),
            'query_coordinate_route_bytes': NQ*(levels*d*4+bool(part)), 'query_placement_passes': levels,
            'original_global_projection_seconds': old_parent_seconds, 'additional_global_projection_seconds': extra_parent_seconds,
            'original_fine_projection_seconds': old_fine_seconds, 'additional_fine_projection_seconds': extra_fine_seconds,
            'old_local_source_window_call_seconds': old_local_search, 'additional_local_source_window_call_seconds': extra_local_search,
            'shared_original_global_source_stage_seconds': oldglobal['seconds'], 'shared_wide_global_source_stage_seconds': sourceglobal['seconds'],
            'scope': 'Per-recipe unique fit nodes. Shared source-stage and local-window calls include qualification/preparation and serve multiple recipes; never sum across policies or label as isolated NN search. Recorded call times are shared-host observations, not end-to-end deployment estimates. Payload excludes embeddings/indexes/IDs/metadata. Flat413 matches backbone row-epochs only.'})
    return records


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit(); a.bind(H/INTENT); intent = read(H/INTENT)
    root, summary = a.stage(PREFIX+'evaluation-v2')
    for stage in [PREFIX+'source-v2', PREFIX+'local200-v1', 'backbone-hierarchy-audit-v1', 'scaled-wide-audit-v1']: a.stage(stage)
    assert {(v['name'], v['dimension']) for v in summary['cases']} == {(n, d) for n in CORE for d in [2, 3]}
    rows, cohorts, macro, means, costrows, diagnostics = [], [], [], [], [], []
    labels = ['fine200short', 'fine200long', 'fine263long', 'parent200', 'flat263_long', 'flat413_long', 'long_local_fine15', 'backbone_fine15']
    for entry in summary['cases']:
        guard(); name, d = entry['name'], entry['dimension']; case = f'{name}-{d}d'; folder = root/case
        a.bind(folder/'complete.json', entry['receipt_sha256']); r = a.receipt(folder)
        for p, digest in r['bindings'].items(): a.bind(p, digest)
        for label in ['fine200long', 'fine263long']:
            a.bind(folder/label/'complete.json', r['fine_receipts'][label]); local = a.receipt(folder/label)
            walk_witnesses(local)
            for p, digest in local['bindings'].items(): a.bind(p, digest)
        walk_witnesses(r); scores = {label: a.array(folder, label+'-recall.f64.npy') for label in labels}
        for policy, fine, parent in [('long_local_fine15', 'fine200long', 'parent200'), ('backbone_fine15', 'fine263long', 'flat263_long')]:
            np.testing.assert_array_equal(scores[policy][:, 0], scores[fine][:, 0]); np.testing.assert_array_equal(scores[policy][:, 1:], scores[parent][:, 1:])
            tr = np.diff(scores[policy], axis=1); diag = r['policy_diagnostics'][policy]
            close(diag['nonmonotone_query_fraction'], np.mean(np.any(tr < -1e-13, axis=1)))
            close(diag['mean_route_source_coverage'], a.array(folder/fine, 'source-route-coverage.f64.npy').mean())
            for j, record in enumerate(diag['transitions']):
                close(record['mean_delta'], tr[:, j].mean()); close(record['loss_fraction'], np.mean(tr[:, j] < -1e-13))
                close(record['quantiles'], np.quantile(tr[:, j], [0, .05, .5, .95, 1]))
        delta = contrasts(scores); close(delta, a.array(folder, 'query-delta.f64.npy')); inf = r['inference']
        assert inf['bootstrap']['family_size'] == 20 and inf['bootstrap']['seed'] == SEED
        check = family_audit(delta, inf['contrasts'], a.array(folder, 'paired-bootstrap-delta.f64.npy'), SEED)
        prefix = {'study': 'hierarchy_wide_extension', 'representation': name, 'dimension': d}
        for c in inf['contrasts']:
            lo, hi = c['conditional_family_adjusted95_interval']
            rows.append({**prefix, **{f: c.get(f, '') for f in FIELDS}, 'delta_pp': 100*c['delta'], 'CI_low_pp': 100*lo,
                'CI_high_pp': 100*hi, 'family_size': 20, 'interval_sign': 'positive' if lo > 2e-13 else 'negative' if hi < -2e-13 else 'crosses_zero'})
        groups, summ = cohort_audit(name, case, inf, delta, columns(), a.bindings)
        cohorts.extend({**prefix, **g} for g in groups); macro.extend({**prefix, **g} for g in summ)
        for label, v in scores.items():
            for j, b in enumerate([15, 250] if label.startswith('fine') else BUDGETS):
                mean = math.fsum(v[:, j])/NQ; close(mean, r['means'][label][j])
                means.append({**prefix, 'arm': label, 'budget': b, 'recall_percent': 100*mean})
        costrows.extend(costs(a, name, d, r))
        diagnostics.append({**prefix, 'query_loss_fraction_by_contrast': np.mean(delta < -1e-13, axis=0).tolist(),
            'query_gain_fraction_by_contrast': np.mean(delta > 1e-13, axis=0).tolist(),
            'query_delta_quantiles_by_contrast': np.quantile(delta, [0, .05, .5, .95, 1], axis=0).tolist(),
            'policy_diagnostics': r['policy_diagnostics'], 'arithmetic_audit': check})
    assert len(rows) == 160 and len(costrows) == 40
    for filename, values in [('all-fixed-contrasts.csv', rows), ('all-cohort-results.csv', cohorts), ('cohort-macro-and-worst.csv', macro),
        ('all-primary-score-means.csv', means), ('recipe-costs.csv', costrows)]: export(out/filename, values)
    write(out/'case-diagnostics.json', diagnostics)
    CONFIG['hierarchy_wide_extension'] = (PREFIX+'evaluation-v2', INTENT, 20, SEED)
    figures = plots(out, 'hierarchy_wide_extension', CORE, columns(), rows, NREF)
    grouped = collections.defaultdict(list)
    for row in rows: grouped[(view_key(row), row['budget'])].append(row)
    groups = [{'comparison': list(v), 'budget': b, 'cases': len(rs), 'interval_sign_counts': dict(collections.Counter(x['interval_sign'] for x in rs)),
        'delta_pp_range': [min(x['delta_pp'] for x in rs), max(x['delta_pp'] for x in rs)]} for (v, b), rs in grouped.items()]
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': 8, 'contrasts': 160,
        'cohort_rows': len(cohorts), 'macro_worst_rows': len(macro), 'cost_rows': 40, 'groups': groups, 'figures': figures,
        'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'),
        'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png', '.svg'] or p.name == 'case-diagnostics.json'},
        'fresh_roles_closed': True, 'automatic_recipe_selection': False, 'artifact_bytes': bytes_guard(), 'scope': intent['interpretation_limits']})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
