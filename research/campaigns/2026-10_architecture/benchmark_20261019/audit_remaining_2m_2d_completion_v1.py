#!/usr/bin/env python3
"""Read-only completion audit adapter for four remaining 2M 2D conditions.

This delegates the accepted panel, diagnostics, and cost checks to the
qualified Wiki/FineWeb v3 audit. It adds only the other registered dataset
targets and an exact frozen cohort-axis check; it does not recalculate scores
or modify the acceptance board.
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
EXPECTED_COHORT_AXES = {
    'monet-clip': {'source_collection'},
    'monet-dino-full': {'source_collection'},
    'jina-multilingual': {'language', 'original_corpus'},
    'minilm-mix': {'corpus'},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def cohort_axis_check(review_path: str | None, dataset: str) -> dict[str, Any]:
    expected = EXPECTED_COHORT_AXES[dataset]
    if not review_path:
        return {'passed': False, 'expected_dimensions': sorted(expected),
                'actual_dimensions': [], 'reason': 'cohort_review_missing'}
    path = Path(review_path).resolve()
    if not path.is_file():
        return {'passed': False, 'path': str(path), 'expected_dimensions': sorted(expected),
                'actual_dimensions': [], 'reason': 'cohort_review_missing'}
    obj = load(path)
    reports = obj.get('reports') if isinstance(obj, dict) else None
    records = [r for r in reports or [] if isinstance(r, dict) and
               r.get('dataset') == dataset and r.get('status') == 'passed']
    actual = {r.get('dimension') for r in records}
    audit_ref = obj.get('source_cohort_manager_audit', {}) if isinstance(obj, dict) else {}
    audit_path = Path(audit_ref.get('path', '')).resolve() if audit_ref.get('path') else None
    audit_ok = bool(audit_path and audit_path.is_file() and
                    sha256(audit_path) == audit_ref.get('sha256'))
    completion_checks = []
    for record in records:
        completion = record.get('completion', {})
        completion_path = Path(completion.get('path', '')).resolve() if completion.get('path') else None
        completion_ok = bool(completion_path and completion_path.is_file() and
                             sha256(completion_path) == completion.get('sha256'))
        completion_obj = load(completion_path) if completion_ok else {}
        completion_dataset = completion_obj.get('dataset_id', completion_obj.get('dataset'))
        completion_checks.append({
            'dimension': record.get('dimension'),
            'completion_path': str(completion_path) if completion_path else None,
            'completion_sha256': completion.get('sha256'),
            'completion_sha_passed': completion_ok,
            'completion_dataset_passed': completion_dataset == dataset,
            'method_panels': record.get('method_panels'),
        })
    record_set_ok = (len(records) == len(expected) and actual == expected and
                     all(r.get('method_panels') == 9 for r in records))
    all_completion_ok = all(r['completion_sha_passed'] and r['completion_dataset_passed']
                            for r in completion_checks)
    passed = bool(obj.get('status') == 'passed' and not obj.get('failures') and
                  audit_ok and record_set_ok and all_completion_ok)
    return {
        'passed': passed,
        'path': str(path),
        'sha256': sha256(path),
        'expected_dimensions': sorted(expected),
        'actual_dimensions': sorted(str(x) for x in actual),
        'source_cohort_manager_audit': {
            'path': str(audit_path) if audit_path else audit_ref.get('path'),
            'sha256': sha256(audit_path) if audit_ok else None,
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
        result['expected_test_cohort_axes'] = sorted(EXPECTED_COHORT_AXES[dataset])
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
