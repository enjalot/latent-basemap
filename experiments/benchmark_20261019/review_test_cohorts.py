"""Independent cohort summaries and cluster-sum bootstrap reconstruction.

Consumes already reviewed test score arrays and independently audited metadata.
Does not import the cohort reporter or read test coordinates/source embeddings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .review_development_reports import (
    ROOT, UNKNOWN, sha, bound, load_json, close, bootstrap, check_effect, check_method,
)


def read_binding(record):
    return load_json(record['path'], record['sha256'])


def binding(path):
    return {'path': str(path), 'sha256': sha(str(path))}


def audit(path, cohort_audit):
    completion = json.loads(path.read_text())
    assert completion['status'] == 'complete'
    assert completion['schema'] == 'benchmark-test-cohort-report-completion-v1'
    spec = read_binding(completion['spec'])
    base = read_binding(completion['base_test_report'])
    base_spec = read_binding(completion['base_test_report_spec'])
    assert completion['base_test_report_spec'] == {
        'path': base['spec_path'], 'sha256': base['spec_sha256']}
    manifest = read_binding(completion['role_manifest'])
    role_audit = read_binding(completion['role_audit'])
    cohort = read_binding(completion['cohort_binding'])
    source = read_binding(cohort['source_cohort_receipt'])
    dataset = completion['dataset_id']
    assert dataset == base['dataset_id'] == spec['dataset_id'] == manifest['dataset_id']
    assert completion['training_rows'] == base['training_rows'] == spec['training_rows']
    assert role_audit['status'] == 'passed' and not role_audit['failures']
    assert role_audit['manifest_sha256'] == completion['role_manifest']['sha256']
    assert cohort['role_manifest_sha256'] == completion['role_manifest']['sha256']
    assert source['role_manifest']['sha256'] == completion['role_manifest']['sha256']
    assert cohort['source_cohort_receipt'] == next(
        item['receipt'] for item in cohort_audit['receipts'] if item['dataset'] == dataset)
    assert cohort['role'] == 'test_queries'
    dimension = completion['cohort_dimension']
    assert dimension == spec['cohort_dimension'] == cohort['dimension']
    labels_binding = source['roles']['test_queries']['dimensions'][dimension]['labels']
    assert cohort['labels']['path'] == labels_binding['path']
    assert cohort['labels']['sha256'] == labels_binding['sha256']
    labels = np.load(bound(labels_binding['path'], labels_binding['sha256']), allow_pickle=False).astype(str)
    group_binding = role_audit['query_identity_groups']['test_queries']
    groups = np.load(bound(group_binding['path'], group_binding['sha256']), allow_pickle=False)
    assert groups.shape == labels.shape == (4096,)
    assert spec['identity_group_ids_path'] == group_binding['path']
    assert spec['identity_group_ids_sha256'] == group_binding['sha256']
    _, counts = np.unique(groups, return_counts=True)
    assert completion['family_count'] == len(counts)
    assert completion['largest_family_query_count'] == counts.max()
    ids_path = Path(manifest['role_id_arrays']['test_queries'])
    if not ids_path.is_absolute(): ids_path = Path(completion['role_manifest']['path']).parent / ids_path
    ids = np.asarray(np.load(bound(ids_path, manifest['role_id_sha256']['test_queries']), allow_pickle=False), dtype=np.int64)
    id_hash = hashlib.sha256(str(ids.dtype).encode() + json.dumps(ids.shape).encode() + ids.tobytes()).hexdigest()
    registration = load_json(base_spec['reporting_registration_path'], base_spec['reporting_registration_sha256'])
    freeze = read_binding(completion['evaluation_freeze'])
    assert completion['cohort_axis'] in freeze['cohorts']['fields'][dataset]
    assert freeze['cohorts']['support_min_queries'] == 30
    threshold = registration['comparative_claim_min_training_rows']
    scope = ('pipeline/pilot diagnostic only; below registered comparative-claim training-size threshold'
             if completion['training_rows'] < threshold else 'registered comparison')
    assert completion['claim_scope'] == scope
    expected_budgets = [f'B{x}' for x in freeze['core_metrics']['budgets']]
    expected_budgets += [f'fraction_{x * 100:g}pct' for x in freeze['core_metrics']['fraction_budgets']]
    loaded, absolute_count = {}, 0
    assert set(completion['reports']) == set(base['scores'])
    assert len(base_spec['scores']) == len(completion['reports'])
    for entry in base_spec['scores']:
        summary_path = bound(entry['summary_path'], entry['summary_sha256'])
        summary = json.loads(summary_path.read_text())
        identity = summary['comparison_identity']
        key = (entry['method'], entry['reference_panel'])
        assert key not in loaded
        assert identity['query_ids_sha256'] == id_hash
        assert identity['query_role'] == 'test_queries'
        assert (identity['method'], identity['reference_panel']) == key
        assert identity['training_rows'] == completion['training_rows']
        assert set(summary['arrays']) == set(entry['arrays_sha256'])
        arrays = {name: np.load(bound(summary_path.parent / filename, entry['arrays_sha256'][name]), allow_pickle=False)
                  for name, filename in summary['arrays'].items()}
        assert list(arrays['budget_labels']) == expected_budgets
        report = read_binding(completion['reports'][f'{key[0]}-{key[1]}.json'])
        assert report['score_summary'] == {'path': str(summary_path), 'sha256': entry['summary_sha256']}
        assert report['cohort_binding'] == completion['cohort_binding']
        assert report['identity_group_ids'] == {'path': group_binding['path'], 'sha256': group_binding['sha256']}
        assert report['claim_scope'] == scope and report['query_role'] == 'test_queries'
        check_method(report, arrays, groups, labels, with_excess=False, with_uncertainty=False)
        for row in report['cohorts']:
            mask = labels == row['cohort']
            if row['status'] != 'scored':
                assert 'absolute_recall_ci95_family_bootstrap' not in row
                continue
            uncertainty = row['uncertainty']
            assert uncertainty['replicates'] == 2000 and uncertainty['seed'] == 20261019
            assert uncertainty['query_count'] == int(mask.sum())
            assert uncertainty['family_count'] == len(np.unique(groups[mask]))
            intervals = row['absolute_recall_ci95_family_bootstrap']
            assert set(intervals) == set(expected_budgets)
            for column, label in enumerate(expected_budgets):
                close(intervals[label], bootstrap(arrays['recall'][mask, column], groups[mask]))
                absolute_count += 1
        loaded[key] = (arrays, summary)
    paired = read_binding(completion['paired_cohort_comparisons'])
    expected = {(r['candidate'], r['control'], panel, budget)
                for r in registration['comparisons']
                for panel in {key[1] for key in loaded}
                if (r['candidate'], panel) in loaded and (r['control'], panel) in loaded
                for budget in registration['primary_budgets']}
    seen, paired_cohort_count = set(), 0
    for item in paired:
        key = tuple(item[k] for k in ('method_a', 'method_b', 'reference_panel', 'budget'))
        assert key not in seen
        seen.add(key)
        a, b, panel, budget = key
        left, ls = loaded[(a, panel)]; right, rs = loaded[(b, panel)]
        for name, value in item['comparison_identity'].items():
            assert value == ls['comparison_identity'][name] == rs['comparison_identity'][name]
        assert item['claim_scope'] == scope and item['query_role'] == 'test_queries'
        assert item['training_rows'] == completion['training_rows']
        ia = int(np.flatnonzero(left['budgets'] == budget)[0]); ib = int(np.flatnonzero(right['budgets'] == budget)[0])
        av, bv = left['recall'][:, ia], right['recall'][:, ib]
        check_effect(item, av, bv, groups)
        rows = item['cohort_comparisons']
        assert len(rows) == len(set(labels)) and {row['cohort'] for row in rows} == set(labels)
        for row in rows:
            mask = labels == row['cohort']; n = int(mask.sum())
            _, sizes = np.unique(groups[mask], return_counts=True)
            assert row['query_count'] == n and row['family_count'] == len(sizes)
            assert row['largest_family_query_count'] == sizes.max()
            status = ('unsupported_unknown' if row['cohort'].strip().lower() in UNKNOWN
                      else 'unsupported_minimum_queries' if n < 30 else 'scored')
            assert row['status'] == status
            if status == 'scored':
                check_effect(row['effect'], av[mask], bv[mask], groups[mask])
                paired_cohort_count += 1
            else:
                assert 'effect' not in row
    assert seen == expected
    return {'completion': binding(path), 'dataset': dataset, 'dimension': dimension,
            'method_panels': len(loaded), 'absolute_cohort_intervals_checked': absolute_count,
            'paired_pooled_intervals_checked': len(paired), 'paired_cohort_intervals_checked': paired_cohort_count,
            'status': 'passed', 'claim_scope': scope}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--completion', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cohort_audit_path = ROOT / 'reports/source-cohort-manager-audit-v1.json'
    source_review = json.loads(cohort_audit_path.read_text())
    assert source_review['status'] == 'passed'
    result = {'schema': 'manager-test-cohort-report-review-v1', 'status': 'passed',
              'reports': [audit(path, source_review) for path in args.completion],
              'source_cohort_manager_audit': binding(cohort_audit_path),
              'reviewer': binding(Path(__file__)),
              'bootstrap_reviewer': binding(Path(__file__).with_name('review_development_reports.py')),
              'scope': 'All cohort summaries and pointwise cluster-bootstrap intervals independently reconstructed from saved score arrays.',
              'test_coordinates_or_source_vectors_opened': False}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
    print(json.dumps(result))
