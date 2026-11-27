"""Independent duration contrasts, cohort exports and actual-node cost audit."""
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from audit_validation_preparation import Audit, rows, close
from fresh_validation_report import cohort_summary
from hierarchy_duration_math import CELLS, NEW, BASE, B4

def run():
    out = Path(os.environ['TRANSFER_OUT']); tick = time.monotonic(); a = Audit()
    evaluation, _ = a.stage('hierarchy-duration-evaluation-v1')
    report, summary = a.stage('hierarchy-duration-report-v1')
    exported = {f: rows(report/f) for f in ['all-fixed-contrasts.csv', 'all-cohort-results.csv',
        'cohort-macro-and-worst.csv', 'hierarchy-duration-costs.csv']}
    cases = []
    for folder in sorted(evaluation.glob('*-?d')):
        guard(); r = a.receipt(folder); name, d = r['name'], r['dimension']; key = folder.name
        fine = {c: a.array(folder, c+'-fine-recall.f64.npy') for c in CELLS}
        policy = {c: a.array(folder, c+'-recall.f64.npy') for c in CELLS+['flat263_long']}
        f0, f1, f2, f3 = [fine[c] for c in CELLS]
        # Alternative parent-difference algebra independently checks interaction.
        delta = np.column_stack([f1-f0, f3-f2, f2-f0, f3-f1, (f3-f1)-(f2-f0),
            policy[NEW[0]]-policy['flat263_long'], policy[NEW[1]]-policy['flat263_long']])
        close(delta, a.array(folder, 'query-delta.f64.npy'))
        replicates = a.array(folder, 'paired-bootstrap-delta.f64.npy')
        ci = np.quantile(replicates, [.05/36, 1-.05/36], axis=0).T
        contrasts = r['inference']['contrasts']; assert len(contrasts) == 18
        assert r['inference']['bootstrap']['family_size'] == 18
        for j, c in enumerate(contrasts):
            close(c['delta'], math.fsum(delta[:, j])/2048)
            close(c['conditional_family_adjusted95_interval'], ci[j])
        cohort = H/'cohorts-v1'/name; cr = a.receipt(cohort)
        a.bind(cohort/'labels.json', cr['files']['labels.json']); labels = read(cohort/'labels.json')
        labels['boundary'] = np.where(a.array(H/'static-evaluation-v2'/key, 'query-boundary.bool.npy'), 'boundary', 'interior').tolist()
        groups = cohort_summary(labels, policy, delta)
        def index(row):
            return next(j for j, c in enumerate(contrasts) if all(str(c.get(f, '')) == row[f]
                for f in ['candidate', 'control', 'space', 'contrast', 'budget']))
        for row in exported['all-fixed-contrasts.csv']:
            if row['representation'] != name or int(row['dimension']) != d: continue
            j = index(row); close(float(row['delta_pp']), 100*math.fsum(delta[:, j])/2048)
            close([float(row['CI_low_pp']), float(row['CI_high_pp'])], 100*ci[j])
        for row in exported['all-cohort-results.csv']:
            if row['representation'] != name or int(row['dimension']) != d: continue
            j = index(row); g = groups[row['axis']]['groups'][row['group']]
            mask = np.asarray(labels[row['axis']]) == row['group']
            assert int(row['queries']) == int(mask.sum()) == g['queries']
            assert (row['eligible'] == 'True') == g['eligible'] == (mask.sum() >= 40)
            close(float(row['descriptive_delta_pp']), 100*math.fsum(delta[mask, j])/mask.sum())
        for row in exported['cohort-macro-and-worst.csv']:
            if row['representation'] != name or int(row['dimension']) != d: continue
            j = index(row); g = groups[row['axis']]; eligible = [v['delta_means'][j] for v in g['groups'].values() if v['eligible']]
            assert len(eligible) == int(row['eligible_groups'])
            assert len(g['unassessable_groups']) == int(row['unassessable_groups'])
            if eligible:
                close(float(row['descriptive_macro_pp']), 100*math.fsum(eligible)/len(eligible))
                close(float(row['descriptive_worst_pp']), 100*min(eligible))
        for cell in NEW:
            np.testing.assert_array_equal(policy[cell][:, 1:], policy[BASE[cell]][:, 1:])
            np.testing.assert_array_equal(policy[cell][:, 0], fine[cell][:, 0])
        cases.append({'name': name, 'dimension': d,
            'query_loss_fractions': np.mean(delta < -1e-13, axis=0).tolist(),
            'query_gain_fractions': np.mean(delta > 1e-13, axis=0).tolist(),
            'policy_nonmonotone_query_fraction': {c: float(np.mean(np.any(np.diff(policy[c], axis=1) < -1e-13, axis=1))) for c in CELLS}})
    for c in exported['hierarchy-duration-costs.csv']:
        key = f"{c['representation']}-{c['dimension']}d"; cell = c['cell']; d = int(c['dimension'])
        parent = a.receipt(H/'scaled-parents-v1'/key)
        if cell == 'flat263_long':
            fits = [a.receipt(H/'large-maps-v1'/key)['fits']['flat263long']]
            levels, support = 1, 262144
        else:
            pe = 100 if cell.startswith('parent100_') else 200
            local = a.receipt(H/('hierarchy-duration-maps-v1' if cell in NEW else 'scaled-local-maps-v1')/key/cell)
            fits = [parent['parent100_fit'] if pe == 100 else parent['parent200_reused_fit']]+[v['fit'] for v in local['fits']]
            levels, support = 2, 262144+16*24576
            assert sum(v['row_epochs'] for v in fits) == pe*262144+16*24576*(33 if cell.endswith('local33') else 100)
        assert int(c['fit_nodes_counted_once']) == len(fits)
        assert int(c['training_row_epochs']) == sum(v['row_epochs'] for v in fits)
        assert int(c['CSR_schedule_checks']) == sum(v['directed_edges_after_pruning']*v['epochs'] for v in fits)
        close(float(c['sum_recorded_fit_call_seconds']), math.fsum(v['seconds'] for v in fits))
        assert int(c['support_coordinate_bytes']) == support*d*4
        assert int(c['reference_coordinate_route_bytes']) == 262144*(levels*d*4+(levels == 2))
    assert len(cases) == 8 and len(exported['all-fixed-contrasts.csv']) == 144
    assert len(exported['hierarchy-duration-costs.csv']) == 40
    write(out/'case-diagnostics.json', cases); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'cases': 8, 'rows_audited': {k: len(v) for k, v in exported.items()},
        'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'),
        'case_diagnostics_sha256': sha(out/'case-diagnostics.json'), 'fresh_roles_closed': True,
        'scope': 'Saved full-stage contrasts, original18-family intervals, cohorts and true fit-node work. Does not rerun search or placement.'})

if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
