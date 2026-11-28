#!/usr/bin/env python3
"""Read-only completion audit adapter for four remaining 2M 2D conditions.

This delegates the accepted panel, diagnostics, and cost checks to the
qualified Wiki/FineWeb v3 audit. It adds only the other registered dataset
targets and exact frozen cohort-axis, audit, and completion checks; it does
not recalculate scores or modify the acceptance board.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.benchmark_20261019 import audit_wiki_fineweb2m_completion_v3 as qualified

DATA = Path('/data2/latent-basemap-research/benchmark-20261019')
DATASETS = ('monet-clip', 'monet-dino-full', 'jina-multilingual', 'minilm-mix')
METHODS = ('N2', 'U2-d', 'U2-n60')
REQUIRED_COHORT_AXES = {
    'monet-clip': {'source_collection'},
    'monet-dino-full': {'source_collection'},
    'jina-multilingual': {'language', 'original_corpus'},
    'minilm-mix': {'corpus'},
}
OPTIONAL_COHORT_AXES = {'jina-multilingual': {'source_register'}}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def _binding(path_value: Any, sha_value: Any) -> tuple[Path | None, bool]:
    if not isinstance(path_value, str) or not isinstance(sha_value, str):
        return None, False
    path = Path(path_value).resolve()
    return path, bool(path.is_file() and sha256(path) == sha_value)


def _audit_receipt(audit: dict[str, Any], dataset: str) -> tuple[dict[str, Any] | None, bool]:
    """Resolve supported accepted source-audit schemas without defaults."""
    records = audit.get('receipts')
    if isinstance(records, list):
        matches = [r for r in records if isinstance(r, dict) and r.get('dataset') == dataset]
        if len(matches) != 1 or not isinstance(matches[0].get('receipt'), dict):
            return None, False
        return matches[0]['receipt'], True
    # MiniLM v5 has its own accepted manager audit with a direct receipt and
    # manifest binding rather than the seven-condition `receipts` array.
    if dataset == 'minilm-mix' and isinstance(audit.get('receipt'), dict):
        manifest = audit.get('manifest')
        if not isinstance(manifest, dict) or not isinstance(manifest.get('path'), str) or not isinstance(manifest.get('sha256'), str):
            return None, False
        return audit['receipt'], True
    return None, False


def cohort_axis_check(review_path: str | None, dataset: str) -> dict[str, Any]:
    expected = REQUIRED_COHORT_AXES[dataset]
    allowed = expected | OPTIONAL_COHORT_AXES.get(dataset, set())
    if not review_path:
        return {'passed': False, 'required_dimensions': sorted(expected), 'allowed_dimensions': sorted(allowed),
                'actual_dimensions': [], 'reason': 'cohort_review_missing'}
    path = Path(review_path).resolve()
    if not path.is_file():
        return {'passed': False, 'path': str(path), 'required_dimensions': sorted(expected),
                'allowed_dimensions': sorted(allowed),
                'actual_dimensions': [], 'reason': 'cohort_review_missing'}
    obj = load(path)
    reports = obj.get('reports') if isinstance(obj, dict) else None
    records = [r for r in reports or [] if isinstance(r, dict) and r.get('dataset') == dataset]
    actual = [r.get('dimension') for r in records]
    audit_ref = obj.get('source_cohort_manager_audit', {}) if isinstance(obj, dict) else {}
    audit_path, audit_file_ok = _binding(audit_ref.get('path'), audit_ref.get('sha256')) if isinstance(audit_ref, dict) else (None, False)
    audit_obj = load(audit_path) if audit_file_ok else {}
    audit_status_ok = (audit_obj.get('status') == 'passed' and not audit_obj.get('failures') and
                       audit_obj.get('embedding_values_or_model_outputs_or_scores_opened') is False)
    audit_receipt_ref, audit_receipt_shape_ok = _audit_receipt(audit_obj, dataset) if audit_status_ok else (None, False)
    audit_receipt_path, audit_receipt_file_ok = _binding(
        audit_receipt_ref.get('path'), audit_receipt_ref.get('sha256')) if audit_receipt_shape_ok else (None, False)
    audit_receipt_obj = load(audit_receipt_path) if audit_receipt_file_ok else {}
    audit_receipt_manifest = audit_receipt_obj.get('role_manifest', {})
    audit_manifest_ref = audit_obj.get('manifest', {}) if isinstance(audit_obj, dict) else {}
    audit_manifest_ok = (audit_receipt_obj.get('dataset_id') == dataset and
                         isinstance(audit_receipt_manifest, dict) and
                         (not audit_manifest_ref or
                          (audit_manifest_ref.get('path') == audit_receipt_manifest.get('path') and
                           audit_manifest_ref.get('sha256') == audit_receipt_manifest.get('sha256'))))
    if audit_manifest_ok and audit_receipt_manifest:
        _, audit_manifest_file_ok = _binding(audit_receipt_manifest.get('path'), audit_receipt_manifest.get('sha256'))
        audit_manifest_ok = audit_manifest_file_ok
    audit_ok = bool(audit_file_ok and audit_status_ok and audit_receipt_file_ok and audit_manifest_ok)
    completion_checks = []
    for record in records:
        completion = record.get('completion', {})
        completion_path, completion_hash_ok = _binding(completion.get('path'), completion.get('sha256')) if isinstance(completion, dict) else (None, False)
        completion_ok = completion_hash_ok
        completion_obj = load(completion_path) if completion_ok else {}
        completion_dataset = completion_obj.get('dataset_id')
        source_metadata = completion_obj.get('source_metadata_binding', {})
        cohort_receipt = source_metadata.get('source_cohort_receipt', {}) if isinstance(source_metadata, dict) else {}
        cohort_receipt_path, cohort_receipt_hash_ok = _binding(
            cohort_receipt.get('path'), cohort_receipt.get('sha256')) if isinstance(cohort_receipt, dict) else (None, False)
        manifest_ref = completion_obj.get('role_manifest', {})
        receipt_obj = load(cohort_receipt_path) if cohort_receipt_hash_ok else {}
        receipt_manifest = receipt_obj.get('role_manifest', {})
        _, completion_manifest_file_ok = _binding(manifest_ref.get('path'), manifest_ref.get('sha256')) if isinstance(manifest_ref, dict) else (None, False)
        manifest_match = (isinstance(manifest_ref, dict) and isinstance(receipt_manifest, dict) and
                          manifest_ref.get('path') == receipt_manifest.get('path') and
                          manifest_ref.get('sha256') == receipt_manifest.get('sha256') and
                          completion_manifest_file_ok)
        receipt_matches_audit = (cohort_receipt_path is not None and audit_receipt_path is not None and
                                 cohort_receipt_path == audit_receipt_path and
                                 cohort_receipt.get('sha256') == audit_receipt_ref.get('sha256'))
        status_ok = (completion_obj.get('status') == 'complete' and not completion_obj.get('failures'))
        report_count_ok = isinstance(completion_obj.get('reports'), dict) and len(completion_obj['reports']) == 9
        completion_checks.append({
            'dimension': record.get('dimension'),
            'completion_path': str(completion_path) if completion_path else None,
            'completion_sha256': completion.get('sha256'),
            'completion_sha_passed': completion_hash_ok,
            'completion_status_passed': status_ok,
            'completion_dataset_passed': completion_dataset == dataset,
            'completion_training_rows_passed': completion_obj.get('training_rows') == 2_000_000,
            'completion_axis_passed': completion_obj.get('cohort_dimension') == record.get('dimension'),
            'completion_panel_count_passed': report_count_ok and record.get('method_panels') == 9,
            'completion_cohort_receipt_passed': cohort_receipt_hash_ok and receipt_obj.get('dataset_id') == dataset,
            'completion_audit_receipt_passed': receipt_matches_audit,
            'completion_manifest_match_passed': manifest_match,
            'method_panels': record.get('method_panels'),
        })
    actual_set = set(actual)
    record_set_ok = (len(records) == len(actual_set) and expected <= actual_set and
                     actual_set <= allowed and all(r.get('status') == 'passed' and r.get('method_panels') == 9 for r in records))
    all_completion_ok = all(all(v for k, v in r.items() if k.endswith('_passed')) for r in completion_checks)
    passed = bool(obj.get('status') == 'passed' and not obj.get('failures') and
                  audit_ok and record_set_ok and all_completion_ok)
    return {
        'passed': passed,
        'path': str(path),
        'sha256': sha256(path),
        'required_dimensions': sorted(expected),
        'allowed_dimensions': sorted(allowed),
        'actual_dimensions': sorted(str(x) for x in actual),
        'source_cohort_manager_audit': {
            'path': str(audit_path) if audit_path else audit_ref.get('path'),
            'sha256': sha256(audit_path) if audit_file_ok else None,
            'status_passed': audit_status_ok,
            'receipt_path': str(audit_receipt_path) if audit_receipt_path else None,
            'receipt_passed': audit_receipt_file_ok,
            'receipt_manifest_passed': audit_manifest_ok,
            'passed': audit_ok,
        },
        'completion_checks': completion_checks,
        'failures': [] if passed else ['cohort_axis_or_completion_binding_mismatch'],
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
    registration_cells = {(c['dataset'], int(c['training_size']), c['method'])
                          for c in registration['cells']}
    targets = [(dataset, 2_000_000, method) for dataset in DATASETS for method in METHODS]
    if any(target not in registration_cells for target in targets):
        raise ValueError('a requested 2M 2D target is absent from frozen registration')
    board_index = {}
    for cell in board.get('cells', []):
        key = (cell.get('dataset'), int(cell.get('size', -1)), cell.get('method'))
        if key in board_index:
            raise ValueError(f'duplicate board cell: {key}')
        board_index[key] = cell
    target_results = []
    for dataset, size, method in targets:
        if (dataset, size, method) not in board_index:
            raise ValueError(f'missing board cell: {(dataset, size, method)}')
        cell = board_index[(dataset, size, method)]
        # The qualified helper verifies fit, exact public/test panel identities,
        # diagnostics closure, report execution, and cost-table row bindings.
        result = qualified.audit_cell(cell, costs.get('cell_rows', []), cost_review, dataset)
        axis_check = cohort_axis_check(cell.get('test_cohort_report_review'), dataset)
        result['checks']['registered_test_cohort_axes'] = axis_check
        if not axis_check['passed']:
            result['missing_requirements'].append('registered_test_cohort_axes')
            result['scientific_cell_complete'] = False
        result['campaign_matrix_scope'] = (
            'The 2M 2D cells for CLIP, Full DINO, Jina multilingual and MiniLM mix are audited here; '
            '2M 3D cells and the remaining registered matrix are separate scopes.'
        )
        result['registered_comparisons'] = ['N2 vs U2-d', 'U2-n60 vs U2-d']
        result['expected_test_cohort_axes'] = sorted(REQUIRED_COHORT_AXES[dataset])
        target_results.append(result)
    output = {
        'schema': 'remaining-four-datasets-2m-2d-completion-audit-v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'authority': {
            'reviews_snapshot': {'path': str(reviews_path.resolve()), 'sha256': sha256(reviews_path),
                                 'updated_utc': board.get('updated_utc')},
            'evaluation_registration': {'path': str(registration_path.resolve()), 'sha256': sha256(registration_path)},
            'reporting_registration': {'path': str(DATA / 'registrations/reporting-v1.json'),
                                       'sha256': sha256(DATA / 'registrations/reporting-v1.json')},
            'cost_candidate': {'path': str(cost_path.resolve()), 'sha256': sha256(cost_path)},
            'cost_manager_review': {'path': str(cost_review_path.resolve()), 'sha256': sha256(cost_review_path)},
            'qualified_audit': {'path': str(Path(qualified.__file__).resolve()),
                                'sha256': sha256(Path(qualified.__file__).resolve())},
        },
        'scope': 'metadata-only; no score arrays, coordinates, embeddings, truth tensors or source vectors read; does not mutate reviews.json',
        'registered_matrix_cells': registration.get('cell_count'),
        'audited_target_cells': len(target_results),
        'campaign_matrix_complete': False,
        'cells': target_results,
        'all_target_cells_scientifically_complete': all(c['scientific_cell_complete'] for c in target_results),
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
    args = ap.parse_args()
    result = run(args.reviews, args.registration, args.cost_table, args.cost_review, args.output)
    print(json.dumps({'output': str(args.output),
                      'all_target_cells_scientifically_complete': result['all_target_cells_scientifically_complete'],
                      'missing_by_cell': {f"{c['dataset']}/{c['method']}": c['missing_requirements']
                                          for c in result['cells']}}, sort_keys=True))


if __name__ == '__main__':
    main()
