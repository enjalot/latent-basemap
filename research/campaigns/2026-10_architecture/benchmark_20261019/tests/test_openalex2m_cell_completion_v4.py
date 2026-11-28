from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.benchmark_20261019.audit_openalex2m_cell_completion_v4 import (
    audit_cell,
    reviewed_panel_identities,
)


def put(path: Path, value: dict) -> str:
    path.write_text(json.dumps(value) + '\n')
    return str(path)


def synthetic_cell(tmp_path: Path, method: str) -> tuple[dict, list[dict], dict]:
    ds = 'openalex-denseon'
    manifest_id = 'synthetic-manifest-2m'
    manifest_path = tmp_path / f'{method}-manifest.json'
    manifest_path.write_text(json.dumps({'dataset_id': ds, 'manifest_id': manifest_id}) + '\n')
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    fit_receipt_path = tmp_path / f'{method}-accepted-fit.json'
    fit_receipt_path.write_text(json.dumps({'status': 'complete'}) + '\n')
    fit_receipt_ref = {'path': str(fit_receipt_path),
                       'sha256': hashlib.sha256(fit_receipt_path.read_bytes()).hexdigest()}
    manifest_ref = {'path': str(manifest_path), 'sha256': manifest_sha}
    cell = {'dataset': ds, 'size': 2_000_000, 'method': method,
            'accepted_public_panels': 6, 'accepted_test_panels': 3,
            'test_summary_paths': []}
    names = ['fit_review', 'public_review', 'coordinate_review', 'public_execution_review',
             'test_review', 'test_execution_review', 'diagnostics_review',
             'diagnostics_execution_review', 'development_report_review',
             'development_report_execution_review', 'test_pooled_report_review',
             'test_cohort_report_review', 'test_report_execution_review']
    ref_counts = {'ref_train_2m': 2_000_000, 'ref_heldout_1000000': 1_000_000,
                  'train_union_proj_3x_2m': 6_000_000}
    summary_refs = {'public': [], 'test': []}
    for role in ('dev_queries', 'fitted_train_prefix4096'):
        for panel, ref_count in ref_counts.items():
            sp = tmp_path / f'{method}-{role}-{panel}.json'
            source_role = {'manifest_id': manifest_id, 'manifest_path': str(manifest_path),
                           'manifest_sha256': manifest_sha}
            user = {'dataset_id': ds, 'method': method, 'training_rows': 2_000_000,
                    'role_manifest_id': manifest_id, 'role_manifest_sha256': manifest_sha,
                    'fit_receipt': str(fit_receipt_path), 'fit_receipt_sha256': fit_receipt_ref['sha256']}
            sp.write_text(json.dumps({'identity': {'config': {'user': user}},
                'source_role_identity': source_role,
                'comparison_identity': {'dataset_id': ds, 'method': method,
                'training_rows': 2_000_000, 'map_dimensions': 2, 'query_role': role,
                'reference_panel': panel, 'reference_count': ref_count}}) + '\n')
            summary_refs['public'].append({'path': str(sp), 'sha256': hashlib.sha256(sp.read_bytes()).hexdigest()})
    for panel, ref_count in ref_counts.items():
        sp = tmp_path / f'{method}-test-{panel}.json'
        source_role = {'manifest_id': manifest_id, 'manifest_path': str(manifest_path),
                       'manifest_sha256': manifest_sha}
        user = {'dataset_id': ds, 'method': method, 'training_rows': 2_000_000,
                'role_manifest_id': manifest_id, 'role_manifest_sha256': manifest_sha,
                'fit_receipt': str(fit_receipt_path), 'fit_receipt_sha256': fit_receipt_ref['sha256']}
        sp.write_text(json.dumps({'identity': {'config': {'user': user}},
            'source_role_identity': source_role,
            'comparison_identity': {'dataset_id': ds, 'method': method,
            'training_rows': 2_000_000, 'map_dimensions': 2, 'query_role': 'test_queries',
            'reference_panel': panel, 'reference_count': ref_count}}) + '\n')
        summary_refs['test'].append({'path': str(sp), 'sha256': hashlib.sha256(sp.read_bytes()).hexdigest()})
    shared = {'status': 'passed', 'dataset_id': ds, 'training_rows': 2_000_000,
              'methods': ['N2', 'U2-d', 'U2-n60']}
    for name in names:
        if name in ('test_pooled_report_review', 'test_cohort_report_review'):
            content = {'status': 'passed', 'reports': [{'dataset': ds, 'status': 'passed'}]}
        elif name in ('development_report_review', 'development_report_execution_review'):
            content = shared
        else:
            content = {'status': 'passed', 'dataset_id': ds,
                       'method': method, 'training_rows': 2_000_000}
        if name in ('public_review', 'coordinate_review', 'public_execution_review'):
            content['panels'] = [{'summary': x, 'role_manifest': manifest_ref}
                                 for x in summary_refs['public']]
        if name in ('test_review', 'test_execution_review'):
            content['panels'] = [{'summary': x, 'role_manifest': manifest_ref}
                                 for x in summary_refs['test']]
        if name == 'fit_review':
            content['fit_receipt'] = fit_receipt_ref
        cell[name] = put(tmp_path / f'{method}-{name}.json', content)
    diagnostic_output = put(tmp_path / f'{method}-diagnostic.json', {
        'status': 'complete', 'dataset_id': ds, 'method': method, 'training_rows': 2_000_000})
    diagnostic_receipt = put(tmp_path / f'{method}-diagnostic-job.json', {'status': 'complete', 'returncode': 0})
    diagnostic_spec = put(tmp_path / f'{method}-diagnostic-spec.json', {'id': f'{method}-diag'})
    diagnostic_review = {
        'status': 'passed', 'reviews': [{
            'input': {'path': diagnostic_output, 'sha256': hashlib.sha256(Path(diagnostic_output).read_bytes()).hexdigest()},
            'dataset_id': ds, 'method': method, 'training_rows': 2_000_000,
            'execution_review': {
                'job': {'path': diagnostic_receipt, 'sha256': hashlib.sha256(Path(diagnostic_receipt).read_bytes()).hexdigest()},
                'job_spec': {'path': diagnostic_spec, 'sha256': hashlib.sha256(Path(diagnostic_spec).read_bytes()).hexdigest()},
            },
        }],
    }
    diag_review_path = put(tmp_path / f'{method}-diagnostics-review.json', diagnostic_review)
    diag_review_sha = hashlib.sha256(Path(diag_review_path).read_bytes()).hexdigest()
    diag_closure_path = put(tmp_path / f'{method}-diagnostics-closure.json', {
        'status': 'passed',
        'independent_review': {'path': diag_review_path, 'sha256': diag_review_sha},
        'executions': [{'expected_outputs': [diagnostic_output],
                        'receipt': {'path': diagnostic_receipt,
                                    'sha256': hashlib.sha256(Path(diagnostic_receipt).read_bytes()).hexdigest()}}],
    })
    cell['diagnostics_review'] = diag_review_path
    cell['diagnostics_execution_review'] = diag_closure_path
    if method.startswith('U'):
        cell['runtime_execution_review'] = put(tmp_path / f'{method}-runtime.json', {'status': 'passed'})
    if method == 'N2':
        cell['density_curve_report_review'] = put(tmp_path / 'density.json', {'status': 'passed'})
        cell['density_curve_execution_review'] = put(tmp_path / 'density-close.json', {'status': 'passed'})
        cell['growth_review'] = put(tmp_path / 'growth.json', {'status': 'passed'})
    cell['test_summary_paths'] = [x['path'] for x in summary_refs['test']]
    fit_receipt = str(fit_receipt_path)
    job_receipt = put(tmp_path / f'{method}-fit-job.json', {'status': 'complete', 'returncode': 0})
    fit_review_sha = hashlib.sha256(Path(cell['fit_review']).read_bytes()).hexdigest()
    cost = {'dataset': ds, 'training_rows': 2_000_000, 'method': method,
            'fit_job_receipt_path': job_receipt,
            'fit_job_receipt_sha256': hashlib.sha256(Path(job_receipt).read_bytes()).hexdigest(),
            'fit_receipt_path': fit_receipt,
            'fit_receipt_sha256': hashlib.sha256(Path(fit_receipt).read_bytes()).hexdigest(),
            'fit_review_path': cell['fit_review'], 'fit_review_sha256': fit_review_sha,
            'fit_review_status': 'passed', 'fit_scheduler_wall_seconds': 2.0,
            'fit_scheduler_cpu_seconds': 1.0, 'fit_peak_rss_bytes': 100,
            'projection_rows': 5_004_096, 'projection_seconds': 2.0,
            'projection_rows_per_second': 2_502_048, 'projection_output_bytes': 10,
            'projection_receipt_path': None if method == 'N2' else put(tmp_path / f'{method}-proj.json', {'status': 'complete'}),
            'projection_receipt_sha256': None, 'projection_peak_rss_bytes': None if method == 'N2' else 100}
    if method != 'N2':
        cost['projection_receipt_sha256'] = hashlib.sha256(Path(cost['projection_receipt_path']).read_bytes()).hexdigest()
    return cell, [cost], {'status': 'passed', 'failures': []}


def test_registered_n2_requires_density_and_growth(tmp_path):
    cell, costs, review = synthetic_cell(tmp_path, 'N2')
    assert audit_cell(cell, costs, review)['scientific_cell_complete']
    del cell['growth_review']
    assert 'growth_review' in audit_cell(cell, costs, review)['missing_requirements']


def test_umap_methods_do_not_require_unregistered_growth(tmp_path):
    for method in ('U2-d', 'U2-n60'):
        cell, costs, review = synthetic_cell(tmp_path, method)
        result = audit_cell(cell, costs, review)
        assert result['scientific_cell_complete']
        assert result['cross_size_growth_required'] is False


def test_cost_review_row_must_match_fit_receipt_and_projection(tmp_path):
    cell, costs, review = synthetic_cell(tmp_path, 'U2-d')
    costs[0]['projection_rows_per_second'] += 10_000
    assert 'cost_bindings' in audit_cell(cell, costs, review)['missing_requirements']


def test_bad_scheduler_receipt_sha_fails_cost_completion(tmp_path):
    cell, costs, review = synthetic_cell(tmp_path, 'U2-d')
    costs[0]['fit_job_receipt_sha256'] = '0' * 64
    assert 'cost_bindings' in audit_cell(cell, costs, review)['missing_requirements']


def test_512k_panel_summaries_do_not_satisfy_2m_cell(tmp_path):
    cell, costs, review = synthetic_cell(tmp_path, 'U2-d')
    bad_refs = []
    for i, panel in enumerate(('ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m')):
        sp = tmp_path / f'wrong512-{i}.json'
        sp.write_text(json.dumps({'comparison_identity': {'dataset_id': 'openalex-denseon',
            'method': 'U2-d', 'training_rows': 524_288, 'map_dimensions': 2,
            'query_role': 'dev_queries' if i < 3 else 'fitted_train_prefix4096',
            'reference_panel': panel, 'reference_count': 1_000_000}}) + '\n')
        bad_refs.append({'summary': {'path': str(sp), 'sha256': hashlib.sha256(sp.read_bytes()).hexdigest()}})
    for field in ('public_review', 'coordinate_review', 'public_execution_review'):
        obj = json.loads(Path(cell[field]).read_text())
        obj['panels'] = bad_refs
        Path(cell[field]).write_text(json.dumps(obj) + '\n')
    assert 'panel_identity_bindings' in audit_cell(cell, costs, review)['missing_requirements']


def test_summary_without_explicit_dataset_identity_is_rejected(tmp_path):
    cell, _, _ = synthetic_cell(tmp_path, 'U2-d')
    panel = 'ref_train_2m'
    summary_path = tmp_path / f'U2-d-dev_queries-{panel}.json'
    summary = json.loads(summary_path.read_text())
    summary.pop('identity', None)
    summary['comparison_identity'].pop('dataset_id', None)
    summary_path.write_text(json.dumps(summary) + '\n')
    bad_summary_ref = {'path': str(summary_path),
                       'sha256': hashlib.sha256(summary_path.read_bytes()).hexdigest()}
    review_path = tmp_path / 'review-with-unbound-dataset.json'
    review = {'status': 'passed', 'panels': [{'summary': bad_summary_ref}]}
    review_path.write_text(json.dumps(review) + '\n')
    review_sha = hashlib.sha256(review_path.read_bytes()).hexdigest()
    expected_fit = json.loads(Path(cell['fit_review']).read_text())['fit_receipt']
    source_role = summary['source_role_identity']
    expected_manifest = {'path': source_role['manifest_path'],
                         'sha256': source_role['manifest_sha256']}
    result = reviewed_panel_identities(str(review_path), review_sha,
                                       method='U2-d', panel_kind='public',
                                       expected_dataset='openalex-denseon',
                                       expected_manifest=expected_manifest,
                                       expected_fit_receipt=expected_fit)
    assert not result['passed']
    assert 'comparison_identity_mismatch' in result['failures']

