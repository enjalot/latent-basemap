from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.benchmark_20261019.audit_openalex2m_cell_completion_v1 import audit_cell


def put(path: Path, value: dict) -> str:
    path.write_text(json.dumps(value) + '\n')
    return str(path)


def synthetic_cell(tmp_path: Path, method: str) -> tuple[dict, list[dict], dict]:
    ds = 'openalex-denseon'
    cell = {'dataset': ds, 'size': 2_000_000, 'method': method,
            'accepted_public_panels': 6, 'accepted_test_panels': 3,
            'test_summary_paths': []}
    names = ['fit_review', 'public_review', 'coordinate_review', 'public_execution_review',
             'test_review', 'test_execution_review', 'diagnostics_review',
             'diagnostics_execution_review', 'development_report_review',
             'development_report_execution_review', 'test_pooled_report_review',
             'test_cohort_report_review', 'test_report_execution_review']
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
        cell[name] = put(tmp_path / f'{method}-{name}.json', content)
    if method.startswith('U'):
        cell['runtime_execution_review'] = put(tmp_path / f'{method}-runtime.json', {'status': 'passed'})
    if method == 'N2':
        cell['density_curve_report_review'] = put(tmp_path / 'density.json', {'status': 'passed'})
        cell['density_curve_execution_review'] = put(tmp_path / 'density-close.json', {'status': 'passed'})
        cell['growth_review'] = put(tmp_path / 'growth.json', {'status': 'passed'})
    for i in range(3):
        cell['test_summary_paths'].append(put(tmp_path / f'{method}-summary-{i}.json', {'panel': i}))
    fit_receipt = put(tmp_path / f'{method}-fit-payload.json', {'fit': True})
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

