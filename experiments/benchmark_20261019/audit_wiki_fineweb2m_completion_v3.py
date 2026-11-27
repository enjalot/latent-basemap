#!/usr/bin/env python3
"""Read-only, root-reviewable evidence audit for Wiki/FineWeb 2M cells.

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
DATASETS = ('minilm-wikipedia-en', 'jina-fineweb-en')
BASE_REQUIRED = {
    'fit_review', 'public_review', 'coordinate_review', 'public_execution_review',
    'test_review', 'test_execution_review', 'diagnostics_review',
    'diagnostics_execution_review', 'development_report_review',
    'development_report_execution_review', 'test_pooled_report_review',
    'test_cohort_report_review', 'test_report_execution_review',
}
REFERENCE_COUNTS = {
    'ref_train_2m': 2_000_000,
    'ref_heldout_1000000': 1_000_000,
    'train_union_proj_3x_2m': 6_000_000,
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


def reviewed_panel_identities(path_value: str, expected_sha: str, *, method: str,
                              panel_kind: str, expected_dataset: str,
                              expected_manifest: dict[str, str],
                              expected_fit_receipt: dict[str, str]) -> dict[str, Any]:
    """Read only summary JSONs bound by a passed review; never score arrays."""
    review_ref = binding(path_value, expected_sha=expected_sha)
    if not review_ref.get('passed'):
        return {'passed': False, 'review': review_ref, 'identities': []}
    review = load(Path(review_ref['path']))
    panels = review.get('panels')
    if not isinstance(panels, list):
        return {'passed': False, 'review': review_ref, 'identities': [], 'reason': 'panels_missing'}
    identities = []
    failures = []
    expected_roles = ({'dev_queries', 'fitted_train_prefix4096'} if panel_kind == 'public'
                      else {'test_queries'})
    for item in panels:
        summary_ref = item.get('summary') if isinstance(item, dict) else None
        if not isinstance(summary_ref, dict):
            failures.append('summary_binding_missing')
            continue
        sr = binding(summary_ref.get('path'), expected_sha=summary_ref.get('sha256'), expected_status=None)
        if not sr.get('passed'):
            failures.append('summary_hash_or_file_invalid')
            continue
        summary = load(Path(sr['path']))
        identity = summary.get('comparison_identity')
        if not isinstance(identity, dict):
            failures.append('comparison_identity_missing')
            continue
        # Dataset identity must agree across the score config, the manifest
        # named by the score's source-role binding, and the independently
        # accepted coordinate review. Never infer a missing identity.
        config_identity = summary.get('identity', {}).get('config', {}).get('user', {})
        source_role = summary.get('source_role_identity', {})
        manifest_path = source_role.get('manifest_path')
        manifest_sha = source_role.get('manifest_sha256')
        manifest_check = binding(manifest_path, expected_sha=manifest_sha, expected_status=None)
        manifest = load(Path(manifest_check['path'])) if manifest_check.get('passed') else {}
        dataset_identity = config_identity.get('dataset_id')
        manifest_identity_ok = bool(
            manifest_check.get('passed') and
            manifest_check.get('path') == str(Path(expected_manifest.get('path', '')).resolve()) and
            manifest_check.get('sha256') == expected_manifest.get('sha256') and
            manifest.get('dataset_id') == expected_dataset and
            source_role.get('manifest_id') == manifest.get('manifest_id') and
            config_identity.get('role_manifest_id') == manifest.get('manifest_id') and
            (config_identity.get('role_manifest_sha256') is None or
             config_identity.get('role_manifest_sha256') == manifest_check.get('sha256'))) 
        fit_path = config_identity.get('fit_receipt')
        fit_sha = config_identity.get('fit_receipt_sha256')
        fit_model_ok = bool(
            fit_path and fit_sha and
            Path(fit_path).resolve() == Path(expected_fit_receipt.get('path', '')).resolve() and
            fit_sha == expected_fit_receipt.get('sha256') and
            Path(fit_path).is_file() and sha256(Path(fit_path)) == fit_sha)
        role = identity.get('query_role')
        panel = identity.get('reference_panel')
        expected_dim = 2
        expected_identity = (
                             dataset_identity == expected_dataset and
                             manifest_identity_ok and fit_model_ok and
                             config_identity.get('method') == method and
                             config_identity.get('training_rows') == 2_000_000 and
                             identity.get('method') == method and
                             identity.get('training_rows') == 2_000_000 and
                             identity.get('map_dimensions') == expected_dim and
                             role in expected_roles and
                             panel in REFERENCE_COUNTS and
                             identity.get('reference_count') == REFERENCE_COUNTS.get(panel))
        if not expected_identity:
            failures.append('comparison_identity_mismatch')
        identities.append({'query_role': role, 'reference_panel': panel,
                           'summary': {'path': sr['path'], 'sha256': sr['sha256']},
                           'comparison_identity': identity,
                           'source_manifest': manifest_check,
                           'manifest_identity_passed': manifest_identity_ok,
                           'accepted_fit_receipt_passed': fit_model_ok,
                           'identity_passed': expected_identity})
    expected_pairs = {(role, panel) for role in expected_roles for panel in REFERENCE_COUNTS}
    observed_pairs = [(x.get('query_role'), x.get('reference_panel')) for x in identities]
    exact_set = len(observed_pairs) == len(set(observed_pairs)) and set(observed_pairs) == expected_pairs
    if not exact_set:
        failures.append('panel_identity_set_mismatch')
    return {'passed': not failures and len(panels) == len(expected_pairs),
            'review': review_ref, 'identities': identities,
            'expected_panel_count': len(expected_pairs), 'actual_panel_count': len(panels),
            'unique_identity_set_exact': exact_set, 'failures': failures}


def diagnostics_binding(cell: dict[str, Any], method: str, dataset: str) -> dict[str, Any]:
    review_ref = binding(cell.get('diagnostics_review'))
    closure_ref = binding(cell.get('diagnostics_execution_review'))
    if not review_ref.get('passed') or not closure_ref.get('passed'):
        return {'passed': False, 'review': review_ref, 'closure': closure_ref,
                'failures': ['review_or_closure_not_passed']}
    review = load(Path(review_ref['path']))
    closure = load(Path(closure_ref['path']))
    records = [r for r in review.get('reviews', []) if isinstance(r, dict) and
               r.get('dataset_id') == dataset and r.get('method') == method and
               r.get('training_rows') == 2_000_000]
    failures = []
    if len(records) != 1:
        failures.append('diagnostic_record_count_not_one')
    if len(records) == 1:
        rec = records[0]
        output_ref = rec.get('input', {})
        output_check = binding(output_ref.get('path'), expected_sha=output_ref.get('sha256'), expected_status=None)
        output_obj = load(Path(output_check['path'])) if output_check.get('passed') else {}
        output_identity_ok = (output_obj.get('status') == 'complete' and
                              output_obj.get('dataset_id') == dataset and
                              output_obj.get('method') == method and
                              output_obj.get('training_rows') == 2_000_000)
        nested = rec.get('execution_review', {})
        producer_receipt = nested.get('job', {})
        producer_spec = nested.get('job_spec', {})
        producer_job_check = binding(producer_receipt.get('path'), expected_sha=producer_receipt.get('sha256'), expected_status=('complete',))
        producer_spec_check = binding(producer_spec.get('path'), expected_sha=producer_spec.get('sha256'), expected_status=None)
        if not output_check.get('passed'):
            failures.append('diagnostic_output_hash_mismatch')
        if not output_identity_ok:
            failures.append('diagnostic_output_identity_mismatch')
        if not producer_job_check.get('passed') or not producer_spec_check.get('passed'):
            failures.append('nested_producer_receipt_or_spec_invalid')
        top_level_review = closure.get('independent_review', {})
        top_level_review_matches = (top_level_review.get('path') == review_ref.get('path') and
                                    top_level_review.get('sha256') == review_ref.get('sha256'))
        matched = False
        independent_review_matches = top_level_review_matches
        for closure_cell in closure.get('cells', []):
            cell_review = closure_cell.get('independent_review', {})
            cell_review_matches = (cell_review.get('path') == review_ref.get('path') and
                                   cell_review.get('sha256') == review_ref.get('sha256'))
            if (closure_cell.get('dataset_id') == dataset and
                closure_cell.get('method') == method and
                closure_cell.get('diagnostic_output') == output_ref and
                closure_cell.get('producer_execution_receipt') == producer_receipt and
                (cell_review_matches or top_level_review_matches)):
                matched = True
                independent_review_matches = True
        if not independent_review_matches:
            failures.append('closure_does_not_bind_independent_review')
        if not matched:
            for execution in closure.get('executions', []):
                expected = execution.get('expected_outputs', [])
                receipt = execution.get('receipt', {})
                if (output_ref.get('path') in expected and
                    receipt.get('path') == producer_receipt.get('path') and
                    receipt.get('sha256') == producer_receipt.get('sha256')):
                    matched = True
        if not matched:
            failures.append('producer_output_not_linked_by_execution_closure')
        return {'passed': not failures, 'review': review_ref, 'closure': closure_ref,
                'matched_diagnostic_record': {'dataset_id': rec.get('dataset_id'), 'method': rec.get('method'),
                                              'training_rows': rec.get('training_rows'),
                                              'diagnostic_output': output_check,
                                              'output_identity_passed': output_identity_ok,
                                              'producer_receipt': producer_job_check,
                                              'producer_spec': producer_spec_check},
                'failures': failures}
    return {'passed': False, 'review': review_ref, 'closure': closure_ref, 'failures': failures}


def audit_cell(cell: dict[str, Any], cost_rows: list[dict[str, Any]],
               cost_review: dict[str, Any], dataset: str) -> dict[str, Any]:
    method = cell['method']
    checks: dict[str, Any] = {}
    for key in sorted(BASE_REQUIRED):
        actual_key = {'public_review': 'public_review' if cell.get('public_review') else 'dev_arithmetic_review',
                      'coordinate_review': 'coordinate_review' if cell.get('coordinate_review') else 'dev_coordinate_review'}.get(key, key)
        checks[key] = (report_binding(cell.get(actual_key), dataset)
                       if key in {'test_pooled_report_review', 'test_cohort_report_review'}
                       else binding(cell.get(actual_key)))
    if method.startswith('U'):
        checks['runtime_execution_review'] = binding(cell.get('runtime_execution_review'))
    

    for key, ref in checks.items():
        if key in {'test_pooled_report_review', 'test_cohort_report_review'}:
            ref['passed'] = bool(ref.get('passed') and ref.get('passed_for_dataset'))
        if not ref.get('passed'):
            continue
        obj = load(Path(ref['path']))
        # Any identity carried explicitly must agree with the registered cell.
        dataset_value = obj.get('dataset_id', obj.get('dataset'))
        if dataset_value is not None and dataset_value != dataset:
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

    # Do not trust board counters as proof of the requested panel population.
    # Reconstruct identities from each passed review's summary path+SHA and the
    # summary's comparison_identity, then require exact set equality across
    # arithmetic, coordinate and execution reviews.
    def get_ref(field: str, fallback: str | None = None) -> dict[str, Any]:
        path = cell.get(field) or (cell.get(fallback) if fallback else None)
        return {'path': path, 'sha256': sha256(Path(path)) if path and Path(path).is_file() else None}

    public_review_field = 'public_review' if cell.get('public_review') else 'dev_arithmetic_review'
    coord_review_field = 'coordinate_review' if cell.get('coordinate_review') else 'dev_coordinate_review'
    public_sources = {
        'bundle': get_ref(public_review_field),
        'coordinate': get_ref(coord_review_field),
        'execution': get_ref('public_execution_review'),
    }
    accepted_fit_review = load(Path(checks['fit_review']['path'])) if checks['fit_review'].get('passed') else {}
    expected_fit_receipt = accepted_fit_review.get('fit_receipt', {})
    coord_review_obj = load(Path(public_sources['coordinate']['path'])) if public_sources['coordinate'].get('path') else {}
    coord_panels = coord_review_obj.get('panels', [])
    expected_manifest = (coord_panels[0].get('role_manifest', {}) if coord_panels else {})
    public_records = {name: reviewed_panel_identities(ref['path'], ref['sha256'],
                                                       method=method, panel_kind='public',
                                                       expected_dataset=dataset,
                                                       expected_manifest=expected_manifest,
                                                       expected_fit_receipt=expected_fit_receipt)
                      for name, ref in public_sources.items()}
    public_sets = [tuple(sorted((x['query_role'], x['reference_panel'],
                                 x['summary']['path'], x['summary']['sha256'])
                                for x in result.get('identities', [])))
                   for result in public_records.values()]
    public_count_ok = (all(r.get('passed') for r in public_records.values()) and
                       len(public_sets) == 3 and len(set(public_sets)) == 1 and
                       len(public_sets[0]) == 6)

    test_sources = {
        'bundle': get_ref('test_review'),
        'execution': get_ref('test_execution_review'),
    }
    test_records = {name: reviewed_panel_identities(ref['path'], ref['sha256'],
                                                     method=method, panel_kind='test',
                                                     expected_dataset=dataset,
                                                     expected_manifest=expected_manifest,
                                                     expected_fit_receipt=expected_fit_receipt)
                    for name, ref in test_sources.items()}
    test_sets = [tuple(sorted((x['query_role'], x['reference_panel'],
                               x['summary']['path'], x['summary']['sha256'])
                              for x in result.get('identities', [])))
                 for result in test_records.values()]
    board_test_summaries = cell.get('test_summary_paths')
    test_summary_set = set()
    test_summary_hashes_ok = True
    if isinstance(board_test_summaries, list):
        for value in board_test_summaries:
            b = binding(value, expected_status=None)
            test_summary_hashes_ok &= bool(b.get('passed'))
            test_summary_set.add(b.get('path'))
    review_test_summary_set = {r[2] for r in (test_sets[0] if test_sets else ())}
    board_test_paths_available = isinstance(board_test_summaries, list)
    test_paths_match = (test_summary_set == review_test_summary_set) if board_test_paths_available else None
    test_count_ok = (all(r.get('passed') for r in test_records.values()) and
                     len(test_sets) == 2 and len(set(test_sets)) == 1 and
                     len(test_sets[0]) == 3 and test_summary_hashes_ok and
                     (test_paths_match is not False))
    checks['panel_identity_bindings'] = {
        'public': public_records, 'test': test_records,
        'public_count_from_review_bound_summaries': len(public_sets[0]) if public_sets else 0,
        'test_count_from_review_bound_summaries': len(test_sets[0]) if test_sets else 0,
        'board_counters': {'public': cell.get('accepted_public_panels'),
                           'test': cell.get('accepted_test_panels')},
        'test_summary_paths_match_board': test_paths_match,
        'board_test_summary_paths_present': board_test_paths_available,
        'passed': public_count_ok and test_count_ok,
    }
    checks['diagnostic_identity_and_closure'] = diagnostics_binding(cell, method, dataset)

    rows = [r for r in cost_rows if r.get('dataset') == dataset and
            r.get('training_rows') == 2_000_000 and r.get('method') == method]
    cost: dict[str, Any] = {'row_count': len(rows), 'passed': False}
    if len(rows) == 1:
        row = rows[0]
        fit_review_sha = sha256(Path(cell['fit_review']))
        fit_receipt_binding = binding(row.get('fit_job_receipt_path'),
                                      expected_sha=row.get('fit_job_receipt_sha256'),
                                      expected_status=('complete',))
        row_fit_review_ok = (row.get('fit_review_path') == str(Path(cell['fit_review']).resolve()) and
                             row.get('fit_review_sha256') == fit_review_sha and
                             row.get('fit_review_status') == 'passed')
        fit_receipt_path = Path(row['fit_receipt_path']) if row.get('fit_receipt_path') else None
        fit_payload_binding = binding(str(fit_receipt_path) if fit_receipt_path else None,
                                      expected_sha=row.get('fit_receipt_sha256'),
                                      expected_status=('complete',))
        fit_payload_ok = bool(fit_payload_binding.get('passed'))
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
                         expected_status=('complete',))
            cost['projection_receipt'] = pr
            projections_ok = projections_ok and pr.get('passed') and row.get('projection_peak_rss_bytes') is not None
        cost.update({
            'fit_job_receipt': fit_receipt_binding,
            'fit_payload_receipt': fit_payload_binding,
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
        cost['passed'] = bool(fit_receipt_binding.get('passed') and fit_payload_ok and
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
        'dataset': dataset, 'training_rows': 2_000_000, 'method': method,
        'board_status': cell.get('status'),
        'registered_comparisons': ['N2 vs U2-d', 'U2-n60 vs U2-d'],
        'cross_size_growth_required': False,
        'cross_size_growth_scope': 'not applicable to these Wiki/FineWeb cells; no registered paired cross-size growth requirement',
        'checks': checks, 'cost': cost,
        'missing_requirements': failed,
        'scientific_cell_complete': not failed,
        'campaign_matrix_complete': False,
        'campaign_matrix_scope': 'The 88-cell registration is tracked separately; this audit covers only the Wiki and FineWeb 2M cells listed above.',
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
    target_ids = [(dataset, 2_000_000, m) for dataset in DATASETS for m in METHODS]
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
        cells.append(audit_cell(board_index[key], costs.get('cell_rows', []), cost_review, key[0]))
    output = {
        'schema': 'wiki-fineweb-2m-cell-completion-evidence-audit-v3',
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
        'campaign_matrix_note': 'These six Wiki/FineWeb cells are audited independently; remaining registered campaign cells are outside scope.',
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
