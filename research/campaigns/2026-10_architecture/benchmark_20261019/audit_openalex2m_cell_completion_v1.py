#!/usr/bin/env python3
"""Read-only, root-reviewable completion evidence audit for three OA 2M cells.

This checks accepted evidence bindings, not numerical outputs. It deliberately
keeps per-cell science completion separate from campaign-wide matrix completion
and from the later all-attempt cost ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATA = Path('/data2/latent-basemap-research/benchmark-20261019')
METHODS = ('N2', 'U2-d', 'U2-n60')
BASE_REQUIRED = {
    'fit_review', 'public_review', 'coordinate_review', 'public_execution_review',
    'test_review', 'test_execution_review', 'diagnostics_review',
    'diagnostics_execution_review', 'development_report_review',
    'development_report_execution_review', 'test_pooled_report_review',
    'test_cohort_report_review', 'test_report_execution_review',
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def binding(path_value: Any, *, expected_sha: str | None = None,
            expected_status: tuple[str, ...] | None = ('passed', 'complete')) -> dict[str, Any]:
    if not isinstance(path_value, str) or not path_value:
        return {'path': path_value, 'present': False, 'passed': False, 'reason': 'missing_path'}
    path = Path(path_value).resolve()
    if not path.is_file():
        return {'path': str(path), 'present': False, 'passed': False, 'reason': 'missing_file'}
    digest = sha256(path)
    result: dict[str, Any] = {'path': str(path), 'sha256': digest, 'present': True}
    if expected_sha is not None and digest != expected_sha:
        result.update(passed=False, reason='sha256_mismatch', expected_sha256=expected_sha)
        return result
    try:
        obj = load(path)
    except Exception as exc:
        result.update(passed=False, reason='invalid_json', error=repr(exc))
        return result
    status = obj.get('status') if isinstance(obj, dict) else None
    failures = obj.get('failures') if isinstance(obj, dict) else None
    passed = (expected_status is None or status in expected_status) and not failures
    result.update(status=status, schema=obj.get('schema') if isinstance(obj, dict) else None,
                  passed=passed, reason=None if passed else 'status_or_failures')
    if isinstance(obj, dict):
        for key in ('dataset_id', 'dataset', 'method', 'methods', 'training_rows',
                    'panels', 'claim_scope'):
            if key in obj:
                result[key] = obj[key]
    return result


def report_binding(path_value: Any, dataset: str) -> dict[str, Any]:
    result = binding(path_value)
    if not result.get('passed'):
        return result
    obj = load(Path(result['path']))
    reports = obj.get('reports')
    if isinstance(reports, list):
        records = [r for r in reports if isinstance(r, dict) and
                   (r.get('dataset') == dataset or r.get('dataset_id') == dataset) and
                   r.get('status', 'passed') == 'passed']
        result['dataset_records'] = len(records)
        result['passed_for_dataset'] = bool(records)
    else:
        identity = obj.get('dataset_id', obj.get('dataset'))
        result['dataset_records'] = int(identity == dataset)
        result['passed_for_dataset'] = identity == dataset
    return result


def audit_cell(cell: dict[str, Any], cost_rows: list[dict[str, Any]],
               cost_review: dict[str, Any]) -> dict[str, Any]:
    method = cell['method']
    checks: dict[str, Any] = {}
    for key in sorted(BASE_REQUIRED):
        actual_key = {'public_review': 'public_review' if cell.get('public_review') else 'dev_arithmetic_review',
                      'coordinate_review': 'coordinate_review' if cell.get('coordinate_review') else 'dev_coordinate_review'}.get(key, key)
        checks[key] = (report_binding(cell.get(actual_key), 'openalex-denseon')
                       if key in {'test_pooled_report_review', 'test_cohort_report_review'}
                       else binding(cell.get(actual_key)))
    if method.startswith('U'):
        checks['runtime_execution_review'] = binding(cell.get('runtime_execution_review'))
    if method == 'N2':
        checks['density_curve_report_review'] = binding(cell.get('density_curve_report_review'))
        checks['density_curve_execution_review'] = binding(cell.get('density_curve_execution_review'))
        checks['growth_review'] = binding(cell.get('growth_review'))

    fit_ref = checks['fit_review']
    for key, ref in checks.items():
        if key in {'test_pooled_report_review', 'test_cohort_report_review'}:
            ref['passed'] = bool(ref.get('passed') and ref.get('passed_for_dataset'))
        if not ref.get('passed'):
            continue
        obj = load(Path(ref['path']))
        # Any identity carried explicitly must agree with the registered cell.
        dataset_value = obj.get('dataset_id', obj.get('dataset'))
        if dataset_value is not None and dataset_value != 'openalex-denseon':
            ref['passed'] = False
            ref['reason'] = 'dataset_identity_mismatch'
        method_value = obj.get('method')
        if method_value is not None and method_value != method:
            ref['passed'] = False
            ref['reason'] = 'method_identity_mismatch'
        methods = obj.get('methods')
        if isinstance(methods, list) and method not in methods:
            ref['passed'] = False
            ref['reason'] = 'method_not_in_report'
        rows = obj.get('training_rows')
        if rows is not None and rows != 2_000_000:
            ref['passed'] = False
            ref['reason'] = 'training_rows_mismatch'

    public_count = cell.get('accepted_public_panels')
    test_count = cell.get('accepted_test_panels')
    summaries = cell.get('test_summary_paths')
    checks['panel_counts'] = {
        'public': public_count, 'test': test_count,
        'test_summary_paths': len(summaries) if isinstance(summaries, list) else None,
        'passed': public_count == 6 and test_count == 3 and
                  isinstance(summaries, list) and len(summaries) == 3 and
                  all(Path(x).is_file() for x in summaries),
    }
    checks['sealed_summary_files'] = [binding(value, expected_status=None) for value in (summaries or [])]
    checks['panel_counts']['passed'] = bool(checks['panel_counts']['passed'] and
                                            len(checks['sealed_summary_files']) == 3 and
                                            all(x.get('passed') for x in checks['sealed_summary_files']))

    rows = [r for r in cost_rows if r.get('dataset') == 'openalex-denseon' and
            r.get('training_rows') == 2_000_000 and r.get('method') == method]
    cost: dict[str, Any] = {'row_count': len(rows), 'passed': False}
    if len(rows) == 1:
        row = rows[0]
        fit_review_sha = sha256(Path(cell['fit_review']))
        fit_receipt_binding = binding(row.get('fit_job_receipt_path'),
                                      expected_sha=row.get('fit_job_receipt_sha256'),
                                      expected_status=None)
        row_fit_review_ok = (row.get('fit_review_path') == str(Path(cell['fit_review']).resolve()) and
                             row.get('fit_review_sha256') == fit_review_sha and
                             row.get('fit_review_status') == 'passed')
        fit_receipt_path = Path(row['fit_receipt_path']) if row.get('fit_receipt_path') else None
        fit_payload_ok = bool(fit_receipt_path and fit_receipt_path.is_file() and
                              sha256(fit_receipt_path) == row.get('fit_receipt_sha256'))
        projections_ok = (row.get('projection_rows') == 5_004_096 and
                          isinstance(row.get('projection_seconds'), (int, float)) and
                          row['projection_seconds'] > 0 and
                          isinstance(row.get('projection_rows_per_second'), (int, float)) and
                          math.isclose(row['projection_rows_per_second'],
                                       row['projection_rows'] / row['projection_seconds'],
                                       rel_tol=1e-5) and
                          isinstance(row.get('projection_output_bytes'), int) and
                          row['projection_output_bytes'] > 0)
        if method == 'N2':
            projection_source = 'combined native fit receipt; separate projection receipt/RSS intentionally unavailable'
            projections_ok = projections_ok and row.get('projection_receipt_path') is None
        else:
            projection_source = 'separate accepted projection-only receipt'
            pr = binding(row.get('projection_receipt_path'),
                         expected_sha=row.get('projection_receipt_sha256'),
                         expected_status=None)
            cost['projection_receipt'] = pr
            projections_ok = projections_ok and pr.get('present') and row.get('projection_peak_rss_bytes') is not None
        cost.update({
            'fit_job_receipt': fit_receipt_binding,
            'fit_payload_receipt_sha_matches': fit_payload_ok,
            'fit_review_matches_board': row_fit_review_ok,
            'fit_scheduler_wall_seconds': row.get('fit_scheduler_wall_seconds'),
            'fit_scheduler_cpu_seconds': row.get('fit_scheduler_cpu_seconds'),
            'fit_peak_rss_bytes': row.get('fit_peak_rss_bytes'),
            'fit_scheduler_peak_sampled_vram_bytes': row.get('fit_scheduler_peak_sampled_vram_bytes'),
            'projection_rows': row.get('projection_rows'),
            'projection_seconds': row.get('projection_seconds'),
            'projection_rows_per_second': row.get('projection_rows_per_second'),
            'projection_peak_rss_bytes': row.get('projection_peak_rss_bytes'),
            'projection_output_bytes': row.get('projection_output_bytes'),
            'projection_measurement_source': projection_source,
        })
        cost['passed'] = bool(fit_receipt_binding.get('present') and fit_payload_ok and
                              row_fit_review_ok and projections_ok and
                              all(isinstance(row.get(k), (int, float)) and row[k] > 0
                                  for k in ('fit_scheduler_wall_seconds', 'fit_scheduler_cpu_seconds',
                                            'fit_peak_rss_bytes')))
    cost['cost_table_review_passed'] = bool(cost_review.get('status') == 'passed' and
                                            not cost_review.get('failures'))
    cost['passed'] = bool(cost['passed'] and cost['cost_table_review_passed'])

    failed = [k for k, v in checks.items() if isinstance(v, dict) and not v.get('passed')]
    if not cost.get('passed'):
        failed.append('cost_bindings')
    return {
        'dataset': 'openalex-denseon', 'training_rows': 2_000_000, 'method': method,
        'board_status': cell.get('status'),
        'registered_comparisons': ['N2 vs U2-d', 'U2-n60 vs U2-d'],
        'cross_size_growth_required': method == 'N2',
        'cross_size_growth_scope': ('registered OpenAlex N2 2M→4M descriptive fixed-seed/fixed-dose diagnostic'
                                    if method == 'N2' else 'not applicable: no registered paired 4M method fit'),
        'checks': checks, 'cost': cost,
        'missing_requirements': failed,
        'scientific_cell_complete': not failed,
        'campaign_matrix_complete': False,
        'campaign_matrix_scope': 'The 88-cell registration is tracked separately; this audit covers only three OpenAlex 2M cells.',
    }


def run(reviews_path: Path, registration_path: Path, cost_path: Path,
        cost_review_path: Path, output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(output_path)
    board = load(reviews_path)
    registration = load(registration_path)
    costs = load(cost_path)
    cost_review = load(cost_review_path)
    if cost_review.get('status') != 'passed' or cost_review.get('candidate', {}).get('sha256') != sha256(cost_path):
        raise ValueError('cost-table manager review does not bind the supplied candidate')
    registered = {(c['dataset'], int(c['training_size']), c['method']) for c in registration['cells']}
    target_ids = [('openalex-denseon', 2_000_000, m) for m in METHODS]
    if any(x not in registered for x in target_ids):
        raise ValueError('target cell missing from frozen registration')
    board_index = {}
    for c in board['cells']:
        key = (c.get('dataset'), int(c.get('size', -1)), c.get('method'))
        if key in board_index:
            raise ValueError(f'duplicate board cell: {key}')
        board_index[key] = c
    cells = []
    for key in target_ids:
        if key not in board_index:
            raise ValueError(f'missing board cell: {key}')
        cells.append(audit_cell(board_index[key], costs.get('cell_rows', []), cost_review))
    output = {
        'schema': 'openalex-2m-cell-completion-evidence-audit-v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'authority': {
            'reviews_snapshot': {'path': str(reviews_path.resolve()), 'sha256': sha256(reviews_path),
                                 'updated_utc': board.get('updated_utc')},
            'evaluation_registration': {'path': str(registration_path.resolve()), 'sha256': sha256(registration_path)},
            'cost_candidate': {'path': str(cost_path.resolve()), 'sha256': sha256(cost_path)},
            'cost_manager_review': {'path': str(cost_review_path.resolve()), 'sha256': sha256(cost_review_path)},
        },
        'scope': 'metadata-only; does not read score arrays, coordinates, embeddings, truth tensors or source vectors; does not mutate reviews.json',
        'registered_matrix_cells': registration.get('cell_count'),
        'board_cells': len(board.get('cells', [])),
        'campaign_matrix_complete': False,
        'campaign_matrix_note': 'These three cells are audited independently; remaining registered campaign cells are outside scope.',
        'cells': cells,
        'all_target_cells_scientifically_complete': all(c['scientific_cell_complete'] for c in cells),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return output


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--reviews', type=Path, required=True)
    ap.add_argument('--registration', type=Path, required=True)
    ap.add_argument('--cost-table', type=Path, required=True)
    ap.add_argument('--cost-review', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    result = run(a.reviews, a.registration, a.cost_table, a.cost_review, a.output)
    print(json.dumps({'output': str(a.output), 'all_target_cells_scientifically_complete': result['all_target_cells_scientifically_complete'],
                      'missing_by_method': {c['method']: c['missing_requirements'] for c in result['cells']}}, sort_keys=True))


if __name__ == '__main__':
    main()
