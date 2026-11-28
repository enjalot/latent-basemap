"""Independent completed-result audit; never opens reserved query vectors."""
import argparse
import csv
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from fresh_validation_math import key, recipe_digest, BUDGETS
from fresh_validation_report import cohort_summary


class Audit:
    def __init__(self): self.bindings = {}

    def bind(self, path, expected=None):
        path = Path(path)
        assert not ('validation-query-roles-v1' in path.parts and path.name == 'query-vectors.f32.npy')
        if str(path) not in self.bindings: self.bindings[str(path)] = sha(path)
        if expected is not None: assert self.bindings[str(path)] == expected, str(path)
        return self.bindings[str(path)]

    def stage(self, name):
        root = H/name; self.bind(root/'terminal.json')
        terminal = read(root/'terminal.json'); assert terminal['status'] == 'complete'
        self.bind(root/'summary.json', terminal['summary_sha256'])
        summary = read(root/'summary.json')
        for p, digest in summary.get('bindings', {}).items(): self.bind(p, digest)
        for f, digest in summary.get('files', {}).items(): self.bind(root/f, digest)
        return root, summary

    def receipt(self, root):
        root = Path(root); self.bind(root/'complete.json')
        r = read(root/'complete.json'); assert r['status'] == 'complete'
        for f, digest in r.get('files', {}).items(): self.bind(root/f, digest)
        for p, digest in r.get('bindings', {}).items(): self.bind(p, digest)
        return r

    def array(self, root, filename):
        root = Path(root); r = self.receipt(root)
        self.bind(root/filename, r['files'][filename])
        return np.load(root/filename, mmap_mode='r')


def rows(path):
    with Path(path).open() as f: return list(csv.DictReader(f))


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-11, rtol=0)


def mature(a, out):
    evaluation, _ = a.stage('mature-transfer-evaluation-v1')
    report, summary = a.stage('mature-transfer-report-v1')
    contrast_rows = rows(report/'all-fixed-contrasts.csv')
    group_rows = rows(report/'all-cohort-results.csv')
    macro_rows = rows(report/'cohort-macro-and-worst.csv')
    means_rows = rows(report/'all-primary-score-means.csv')
    cost_rows = rows(report/'recipe-costs.csv')
    common_rows = rows(report/'all-eight-spaces-versus-flat263-original-families.csv')
    case_records, cache = [], {}
    for case_root in sorted(evaluation.glob('*-?d')):
        guard(); r = a.receipt(case_root); name, d = r['name'], r['dimension']; k = case_root.name
        controls = {'flat263_long': (H/'large-evaluation-v1'/k, 'flat263-long-recall.f64.npy'),
                    'small_fine15': (H/'zoom-evaluation-v1'/k, 'fine15-recall.f64.npy'),
                    'small_whole250': (H/'static-evaluation-v2'/k, 'whole250-recall.f64.npy')}
        arrays = {'mature_fine15': a.array(case_root, 'mature_fine15-recall.f64.npy')}
        arrays.update({label: a.array(root, f) for label, (root, f) in controls.items()})
        close(arrays['mature_fine15'][:, 0], a.array(case_root, 'fine-recall.f64.npy')[:, 0])
        np.testing.assert_array_equal(arrays['mature_fine15'][:, 1:],
            a.array(H/'large-evaluation-v1'/k, 'coarse200-recall.f64.npy')[:, 1:])
        contrasts = r['inference']['contrasts']
        assert len(contrasts) == 12 and r['inference']['bootstrap']['family_size'] == 12
        delta = np.column_stack([arrays[c['candidate']][:, BUDGETS.index(c['budget'])]-
                                 arrays[c['control']][:, BUDGETS.index(c['budget'])] for c in contrasts])
        reps = a.array(case_root, 'paired-bootstrap-delta.f64.npy')
        assert reps.shape == (20000, 12)
        ci = np.quantile(reps, [.05/24, 1-.05/24], axis=0).T
        for j, c in enumerate(contrasts):
            close(c['delta'], math.fsum(delta[:, j])/2048)
            close(c['conditional_family_adjusted95_interval'], ci[j])
        cohort_root = H/'cohorts-v1'/name
        cr = a.receipt(cohort_root)
        a.bind(cohort_root/'labels.json', cr['files']['labels.json'])
        axes = read(cohort_root/'labels.json')
        boundary = a.array(H/'static-evaluation-v2'/k, 'query-boundary.bool.npy')
        axes['boundary'] = np.where(boundary, 'boundary', 'interior').tolist()
        # Exercise the future validation report's grouping logic against all old
        # full-query cohorts, while independently checking its exported means.
        grouped = cohort_summary(axes, arrays, delta)
        for line in [x for x in contrast_rows if x['representation'] == name and int(x['dimension']) == d]:
            j = next(i for i, c in enumerate(contrasts) if c['candidate'] == line['candidate'] and
                     c['control'] == line['control'] and c['budget'] == int(line['budget']))
            close(float(line['delta_pp']), 100*math.fsum(delta[:, j])/2048)
            close([float(line['CI_low_pp']), float(line['CI_high_pp'])], ci[j]*100)
        for line in [x for x in group_rows if x['representation'] == name and int(x['dimension']) == d]:
            j = next(i for i, c in enumerate(contrasts) if c['candidate'] == line['candidate'] and
                     c['control'] == line['control'] and c['budget'] == int(line['budget']))
            g = grouped[line['axis']]['groups'][line['group']]
            mask = np.asarray(axes[line['axis']]) == line['group']
            assert int(line['queries']) == int(mask.sum()) == g['queries']
            assert (line['eligible'] == 'True') == g['eligible'] == (mask.sum() >= 40)
            close(float(line['descriptive_delta_pp']), 100*math.fsum(delta[mask, j])/int(mask.sum()))
            close(float(line['descriptive_delta_pp']), 100*g['delta_means'][j])
        for line in [x for x in macro_rows if x['representation'] == name and int(x['dimension']) == d]:
            j = next(i for i, c in enumerate(contrasts) if c['candidate'] == line['candidate'] and
                     c['control'] == line['control'] and c['budget'] == int(line['budget']))
            g = grouped[line['axis']]; eligible = [v['delta_means'][j] for v in g['groups'].values() if v['eligible']]
            assert len(eligible) == int(line['eligible_groups'])
            assert len(g['unassessable_groups']) == int(line['unassessable_groups'])
            if eligible:
                close(float(line['descriptive_macro_pp']), 100*math.fsum(eligible)/len(eligible))
                close(float(line['descriptive_worst_pp']), 100*min(eligible))
            else: assert line['descriptive_macro_pp'] == line['descriptive_worst_pp'] == ''
        for line in [x for x in means_rows if x['representation'] == name and int(x['dimension']) == d]:
            if line['arm'] in arrays:
                close(float(line['recall_percent']), 100*arrays[line['arm']][:, BUDGETS.index(int(line['budget']))].mean())
        nonmonotone = float(np.mean(np.any(np.diff(arrays['mature_fine15'], axis=1) < -1e-13, axis=1)))
        close(r['policy_nonmonotone_query_fraction'], nonmonotone)
        cache[(name, d)] = (r, arrays)
        case_records.append({'name': name, 'dimension': d, 'nonmonotone_fraction': nonmonotone,
                             'query_loss_fractions_vs_flat': np.mean(arrays['mature_fine15']-arrays['flat263_long'] < -1e-13, axis=0).tolist()})
    assert len(case_records) == 8 and len(contrast_rows) == 96 and len(group_rows) == 1992
    # Independently recover cost quantities from actual fit nodes and arrays.
    for c in cost_rows:
        name, d, arm = c['representation'], int(c['dimension']), c['arm']; k = f'{name}-{d}d'
        large = a.receipt(H/'large-maps-v1'/k)
        parent = a.receipt(H/'parent-maps-v2'/k)
        if arm == 'mature_fine15':
            local = a.receipt(H/'mature-transfer-maps-v1'/k/'parent200_local33')
            fits = [large['fits']['coarse200']]+[v['fit'] for v in local['fits']]
            coordinate_rows = 262144+16*24576; levels = 2
        elif arm == 'flat263_long':
            fits = [large['fits']['flat263long']]; coordinate_rows, levels = 262144, 1
        elif arm == 'small_fine15':
            local = a.receipt(H/'local-maps-v2'/k)
            fits = [parent['parent']]+[v['fit'] for v in local['fits']]
            coordinate_rows, levels = 65536+16*6144, 2
        else:
            assert arm == 'small_whole250'; fits = [parent['parent'], parent['whole_continuation']]
            coordinate_rows, levels = 65536, 1
        assert int(c['fit_nodes_counted_once']) == len(fits)
        assert int(c['training_row_epochs']) == sum(v['row_epochs'] for v in fits)
        assert int(c['CSR_schedule_checks']) == sum(v['directed_edges_after_pruning']*v['epochs'] for v in fits)
        close(float(c['sum_recorded_fit_call_seconds']), math.fsum(v['seconds'] for v in fits))
        assert int(c['support_coordinate_bytes']) == coordinate_rows*d*4
        assert int(c['reference_coordinate_and_route_bytes']) == 262144*(levels*d*4+(levels == 2))
    assert len(cost_rows) == 32 and len(common_rows) == 64
    for c in common_rows:
        name, d, budget = c['representation'], int(c['dimension']), int(c['budget'])
        if c['evidence_role'] == 'earlier_core_development':
            r = a.receipt(H/'scaled-evaluation-v1'/f'{name}-{d}d'); family = 20; candidate = 'parent200_local33'
        else:
            r = cache[(name, d)][0]; family = 12; candidate = 'mature_fine15'
        assert int(c['original_family_size']) == family
        match = next(x for x in r['inference']['contrasts'] if x['candidate'] == candidate and
                     x['control'] == 'flat263_long' and x['budget'] == budget)
        close(float(c['delta_pp']), 100*match['delta'])
        close([float(c['CI_low_pp']), float(c['CI_high_pp'])], np.asarray(match['conditional_family_adjusted95_interval'])*100)
    write(out/'case-diagnostics.json', case_records)
    return {'cases': 8, 'contrasts': len(contrast_rows), 'cohort_rows': len(group_rows),
            'macro_worst_rows': len(macro_rows), 'cost_rows': len(cost_rows), 'original_family_common_comparison_rows': 64,
            'future_validation_cohort_logic_replayed_on_full_old_queries': True,
            'all_saved_conditional_intervals_and_scalar_means_verified': True}


def replay(a, out):
    catalog_root, catalog_summary = a.stage('fresh-validation-catalog-v2')
    a.bind(catalog_root/'catalog.json', catalog_summary['catalog_sha256'])
    catalog = read(catalog_root/'catalog.json'); assert not catalog['pending']
    expected = {key(r): recipe_digest(r) for r in catalog['recipes']}; covered = {}
    source_queries, checks, nn_qualifications = 0, 0, []
    for name in ['fresh-validation-source-canary-v1', 'fresh-validation-extra-source-canary-v1']:
        root, summary = a.stage(name); assert summary['mode'] == 'development_canary'
        assert not summary['fresh_vectors_source_truth_opened']
        a.bind(root/'bindings.json', summary['bindings_sha256'])
        for p, digest in read(root/'bindings.json').items(): a.bind(p, digest)
        for panel in summary['populations']:
            dest = root/panel['name']; a.bind(dest/'complete.json', panel['receipt_sha256'])
            record = a.receipt(dest); source_queries += record['queries']
            for sub in dest.rglob('complete.json'):
                r = a.receipt(sub.parent)
                q = r.get('qualification', {})
                if 'min_recall' in q: nn_qualifications.append(q['min_recall'])
    for name in ['fresh-validation-report-canary-v2', 'fresh-validation-extra-report-canary-v1']:
        root, summary = a.stage(name); assert summary['mode'] == 'development_canary'
        assert not summary['fresh_quality_opened']
        a.bind(root/'bindings.json', summary['bindings_sha256'])
        for p, digest in read(root/'bindings.json').items(): a.bind(p, digest)
        a.bind(root/'canary-qualification.json', summary['canary_qualification_sha256'])
        qualification = read(root/'canary-qualification.json'); assert qualification['status'] == 'passed'
        assert not qualification['fresh_queries_opened'] and not qualification['scientific_comparisons']
        for r in qualification['checks']:
            assert r['bit_exact'] and r['queries'] == 16
            assert expected[r['recipe_key']] == r['recipe_sha256']
            covered[r['recipe_key']] = r['recipe_sha256']; checks += 1
    assert covered == expected and len(covered) == 64 and checks == 72
    assert source_queries == 192 and min(nn_qualifications) >= .98
    write(out/'qualified-recipes.json', covered)
    return {'unique_recipe_descriptors_qualified': 64, 'recipe_replay_cases_including_parent_overlap': checks,
            'old_queries_per_recipe': 16, 'source_queries_including_extra_replay': source_queries,
            'NN30_witness_qualifications': len(nn_qualifications), 'minimum_NN30_witness_recall': min(nn_qualifications),
            'source_truth_cohorts_routes_coordinates_and_scores_bit_exact': True,
            'catalog_is_not_final_nomination': True, 'fresh_vectors_source_truth_quality_opened': False}


def run(kind):
    out = Path(os.environ['TRANSFER_OUT']); tick = time.monotonic(); a = Audit()
    result = mature(a, out) if kind == 'mature' else replay(a, out)
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'kind': kind,
        'seconds': time.monotonic()-tick, **result, 'verified_bindings': len(a.bindings),
        'bindings_sha256': sha(out/'bindings.json'), 'fresh_roles_closed': True})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--kind', choices=['mature', 'replay'], required=True)
    with threadpool_limits(limits=2): run(p.parse_args().kind)
