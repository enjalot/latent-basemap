"""Paired development gains and measured cost for corrected dimension/growth."""
import json
from datetime import datetime
from pathlib import Path
import sys
import numpy as np
from .bootstrap import ROOT, sha, write
from .compare_ranking import reviewed_panels, bound_array, effect


def closure_elapsed(key, fit_job):
    closure = json.loads((ROOT/'diagnostics'/key/'complete.json').read_text())
    assert closure['status'] == 'complete'
    jobs = []
    for record in closure['jobs']:
        assert sha(record['path']) == record['sha256']
        jobs.append(json.loads(Path(record['path']).read_text()))
    assert all(j['status'] == 'complete' for j in jobs)
    start = datetime.fromisoformat(fit_job['started_utc'])
    end = max(datetime.fromisoformat(j['ended_utc']) for j in jobs)
    return (end-start).total_seconds()


def run(candidate_key, baseline_key, kind):
    assert kind in ('dimension', 'growth')
    paths = [ROOT/'correction'/k/'fit_receipt.json' for k in (candidate_key, baseline_key)]
    candidate, baseline = [json.loads(p.read_text()) for p in paths]
    a, b = candidate['binding'], baseline['binding']
    assert all(f['status'] == 'complete' and f['realized_positive_lr_updates'] == f['target_updates']
               for f in (candidate, baseline))
    for key in ('role_manifest_sha256', 'core_source_sha256', 'runner_source_sha256',
                'umap_vendor_site_sha256', 'input_dim'):
        assert a[key] == b[key], key
    for key in ('recipe_id', 'seed', 'horizon_law', 'dose_multiplier'):
        assert a['recipe'][key] == b['recipe'][key], key
    variable = {'n_components'} if kind == 'dimension' else {'rankneg_window', 'total_steps_estimate', 'n_epochs'}
    assert {k: v for k, v in a['constructor'].items() if k not in variable} == {
        k: v for k, v in b['constructor'].items() if k not in variable}
    if kind == 'dimension':
        assert (a['dimension'], b['dimension'], a['train_rows'], b['train_rows']) == (3, 2, 2000000, 2000000)
        assert a['edges_sha256'] == b['edges_sha256']
        assert candidate['target_updates'] == baseline['target_updates']
    else:
        assert (a['dimension'], b['dimension'], a['train_rows'], b['train_rows']) == (2, 2, 4000000, 2000000)
    ap, ar = reviewed_panels(candidate_key)
    bp, br = reviewed_panels(baseline_key)
    cohort_path = ROOT/'reports/research-cohort-registry-v1.json'
    cohort = next(c for c in json.loads(cohort_path.read_text()) if c['dataset'] == 'openalex-denseon')
    assert cohort['role_manifest']['sha256'] == a['role_manifest_sha256']
    groups = {role: bound_array(info['groups']) for role, info in cohort['query_roles'].items()}
    labels = {axis: bound_array(info['labels']) for axis, info in cohort['cohorts'].items()}
    keys = list(ap) if kind == 'dimension' else [k for k in ap if k[1] == 'ref_heldout_1000000']
    assert len(keys) == (6 if kind == 'dimension' else 2)
    rows = []
    for key in keys:
        sa, aa, _ = ap[key]
        sb, ab, _ = bp[key]
        for field in ('query_ids_sha256', 'reference_ids_set_sha256', 'truth_identity_sha256', 'reference_count'):
            assert sa['comparison_identity'][field] == sb['comparison_identity'][field]
        np.testing.assert_array_equal(aa['budget_labels'], ab['budget_labels'])
        role, panel = key
        budgets = aa['budget_labels'].tolist()
        row = dict(query_role=role, reference_panel=panel,
                   budgets={label: effect(aa['recall'][:, j], ab['recall'][:, j], groups[role])
                            for j, label in enumerate(budgets)})
        if role == 'dev_queries':
            idx = budgets.index('B250')
            row['cohorts'] = []
            for axis, values in labels.items():
                for value in np.unique(values):
                    mask = values == value
                    count = int(mask.sum())
                    unknown = str(value).strip().lower() in ('', 'unknown', '__unknown__', 'none', 'null', 'n/a', 'na')
                    item = dict(axis=axis, value=str(value), queries=count,
                                status='unsupported' if unknown or count < 30 else 'scored')
                    if item['status'] == 'scored':
                        item['B250'] = effect(aa['recall'][mask, idx], ab['recall'][mask, idx], groups[role][mask])
                    row['cohorts'].append(item)
        rows.append(row)
    jobs = [json.loads((ROOT/'jobs'/k/'receipt.json').read_text()) for k in (candidate_key, baseline_key)]
    assert all(j['status'] == 'complete' and j['returncode'] == 0 for j in jobs)
    primary = next(r for r in rows if r['query_role'] == 'dev_queries' and r['reference_panel'] == 'ref_heldout_1000000')
    output = ROOT/'reports'/f'{candidate_key}-versus-{baseline_key}.json'
    assert not output.exists()
    write(output, dict(schema='corrected-common-baseline-development-comparison-v1', status='complete',
        kind=kind, dataset='openalex-denseon', candidate=candidate_key, baseline=baseline_key,
        fits=[dict(path=str(p), sha256=sha(p)) for p in paths], score_reviews=[ar, br],
        cohort_registry_sha256=sha(cohort_path), panels=rows,
        measured_costs=dict(candidate_fit_seconds=candidate['fit_seconds'], baseline_fit_seconds=baseline['fit_seconds'],
            fit_seconds_ratio=candidate['fit_seconds']/baseline['fit_seconds'],
            candidate_full_gpu_job_seconds=jobs[0]['gpu_stage_seconds'],
            baseline_full_gpu_job_seconds=jobs[1]['gpu_stage_seconds'],
            candidate_development_closure_elapsed_seconds=closure_elapsed(candidate_key,jobs[0]),
            baseline_development_closure_elapsed_seconds=closure_elapsed(baseline_key,jobs[1]),
            closure_scope='Fit start through final registered development diagnostic review; includes scoring and queueing after fit start, excludes earlier data/graph/truth preparation.',
            candidate_projection_seconds={k: v['projection_seconds'] for k, v in candidate['inference_roles'].items()},
            baseline_projection_seconds={k: v['projection_seconds'] for k, v in baseline['inference_roles'].items()},
            projection_scope='Includes source reads, normalization, inference and coordinate writes; not pure network latency.',
            primary_gain_pp_per_new_gpu_job_hour={k: v['difference_pp']/(jobs[0]['gpu_stage_seconds']/3600)
                                                for k, v in primary['budgets'].items()}),
        bootstrap='2000 paired whole-family draws, seed20261019; conditional pointwise 95% intervals',
        interpretation=('Common recipe, same training rows and successful update budget, different output dimension; single-seed development comparison.'
                        if kind == 'dimension' else
                        'Fixed 1M reference population and fixed queries; training support and edge-scaled update budget both increase. This does not isolate support size from optimization dose.'),
        excluded_from_paired_growth=('Changed train and union reference populations' if kind == 'growth' else None),
        sealed_test_opened=False))
    print(json.dumps(dict(status='complete', kind=kind, panels=len(rows), output=str(output))))


if __name__ == '__main__':
    run(*sys.argv[1:])
