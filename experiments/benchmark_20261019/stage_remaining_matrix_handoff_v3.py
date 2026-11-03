"""Freeze a read-only 88-cell handoff with registration-conditioned milestones."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import stage_remaining_matrix_handoff_v1 as v1

ROOT = v1.ROOT
OUT = ROOT / 'reports/remaining-matrix-handoff-20261020T1250Z-v3'
INPUTS = {
    **v1.INPUTS,
    'diagnostics_registration': ROOT / 'registrations/diagnostics-v1.json',
    'reporting_registration': ROOT / 'registrations/reporting-v1.json',
}
ROLE_LINEAGE = v1.ROLE_LINEAGE
DATASET_TOKENS = v1.DATASET_TOKENS
sha_bytes = v1.sha_bytes
sha_file = v1.sha_file
write_new = v1.write_new
artifact = v1.artifact
fit_artifact = v1.fit_artifact
registration_artifacts = v1.registration_artifacts
candidate_scheduler_artifacts = v1.candidate_scheduler_artifacts


def evidence_path_fields(row: dict) -> list[dict]:
    fields = (
        'fit_review', 'runtime_execution_review', 'diagnostics_review',
        'development_report_review', 'development_report_execution_review',
        'development_year_bin_report_review', 'six_budget_development_report_review',
        'six_budget_report_manager_acceptance', 'test_review', 'test_cohort_report_review',
        'test_pooled_report_review', 'test_report_execution_review', 'test_execution_review',
        'public_review', 'public_execution_review', 'public_truth_review',
        'consolidated_public_review', 'completion_review', 'cost_ledger_review',
        'growth_review', 'density_curve_report_review', 'density_curve_execution_review',
    )
    result = []
    for name in fields:
        path = row.get(name)
        if path:
            bound = artifact(path)
            if bound:
                result.append({'kind': name, **bound})
    return result

METHOD_DIMENSIONS = {'N2': 2, 'U2-d': 2, 'U2-n60': 2, 'N3': 3, 'U3-d': 3}


def has_accepted_completion(row: dict, key: tuple) -> bool:
    """A passed completion review is authoritative for its exact cell record."""
    path = row.get('completion_review')
    if not path or not Path(path).is_file():
        return False
    try:
        review = json.loads(Path(path).read_text())
    except Exception:
        return False
    if review.get('status') != 'passed':
        return False
    expected_hash = row.get('completion_review_sha256')
    if expected_hash and sha_file(Path(path)) != expected_hash:
        return False
    exact = next((c for c in review.get('cells', [])
                  if (c.get('dataset'), c.get('method'),
                      int(c.get('size', c.get('training_rows', -1)))) == key), None)
    if exact is None:
        return False
    if review.get('schema') == 'manager-scientific-cell-completion-review-v1':
        return exact.get('scientific_cell_complete') is True
    if review.get('schema') == 'manager-pilot-completion-review-v1':
        # The pilot schema predates scientific_cell_complete. Require its exact
        # panel counts and receipt-matched cost bit instead of treating any row
        # with the same key as a completion.
        return (int(exact.get('training_rows', -1)) == key[2]
                and int(exact.get('public_panels', 0)) == 6
                and int(exact.get('test_panels', 0)) == 3
                and exact.get('cost_ledger_receipt_matched') is True)
    return False


def comparison_registered(cell: dict, reporting: dict) -> bool:
    size = int(cell['training_size'])
    if size < int(reporting['comparative_claim_min_training_rows']):
        return False
    method = cell['method']
    dimension = METHOD_DIMENSIONS[method]
    for pair in reporting['comparisons']:
        declared_sizes = pair.get('training_rows')
        if declared_sizes is not None and size not in declared_sizes:
            continue
        if dimension != int(pair['dimensions']):
            continue
        if method in (pair['candidate'], pair['control']):
            return True
    return False


def missing_steps(cell: dict, row: dict, registration: dict,
                  diagnostics: dict, reporting: dict) -> list[str]:
    """Return only unaccepted milestones applicable to this registered cell."""
    dataset, method, size = cell['dataset'], cell['method'], int(cell['training_size'])
    key = (dataset, method, size)
    if has_accepted_completion(row, key):
        return []
    missing = []
    if not row.get('fit_review'):
        missing.append('full registered fit and independent fit/runtime acceptance')
    public = int(row.get('accepted_public_panels') or 0)
    test = int(row.get('accepted_test_panels') or 0)
    if public < 6:
        missing.append(f'accepted public development/fitted panels: {public}/6')
    if test < 3:
        missing.append(f'accepted sealed-test panels: {test}/3')

    if not row.get('diagnostics_review'):
        missing.append('registered bounded geometry and collapse diagnostics')
    if not (row.get('development_report_review') or
            row.get('development_report_execution_review')):
        missing.append('development pooled/source-cohort report')
    cohort_fields = registration['cohorts']['fields'].get(dataset, [])
    if 'year bin' in cohort_fields and not row.get('development_year_bin_report_review'):
        missing.append('OpenAlex development year-bin report')
    if not row.get('test_cohort_report_review'):
        missing.append('sealed-test source-cohort report for registered cohort fields')
    if not (row.get('test_report_execution_review') or row.get('test_execution_review')):
        missing.append('test report execution closure')
    if comparison_registered(cell, reporting) and not comparison_closures_pass(row, cell):
        missing.append('completion audit pending: registered paired-comparison closure is not confirmed')
    return missing


def _read_passed(path_value):
    if not path_value or not Path(path_value).is_file():
        return None
    try:
        value = json.loads(Path(path_value).read_text())
    except Exception:
        return None
    return value if value.get('status') == 'passed' else None


def comparison_closures_pass(row: dict, cell: dict) -> bool:
    dev = _read_passed(row.get('development_report_execution_review'))
    test = _read_passed(row.get('test_report_execution_review'))
    if not dev or not test:
        return False
    if (dev.get('dataset') != cell['dataset'] or test.get('dataset') != cell['dataset']
            or int(dev.get('training_rows', -1)) != int(cell['training_size'])
            or int(test.get('training_rows', -1)) != int(cell['training_size'])):
        return False
    if int(dev.get('paired_budget_effects_checked') or 0) < 1:
        return False
    method = cell['method']
    return method in dev.get('methods', [])


def build_report() -> dict:
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    evidence = OUT / 'evidence'
    evidence.mkdir()
    snap, parsed = {}, {}
    for name, source in INPUTS.items():
        raw = source.read_bytes()
        target = evidence / f'{name}.json'
        target.write_bytes(raw)
        snap[name] = {
            'source_path': str(source), 'snapshot_path': str(target),
            'bytes': len(raw), 'sha256': sha_bytes(raw),
            'source_mtime_ns': source.stat().st_mtime_ns,
        }
        parsed[name] = json.loads(raw)

    registration = parsed['registration']
    reviews, status = parsed['reviews'], parsed['status']
    diagnostics = parsed['diagnostics_registration']
    reporting = parsed['reporting_registration']
    if len(registration['cells']) != 88 or registration.get('cell_count') != 88:
        raise ValueError('registration does not contain the expected 88 cells')
    review_map = {(x['dataset'], x['method'], int(x.get('size', x.get('training_size')))): x
                  for x in reviews.get('cells', [])}
    status_map = {(x['dataset'], x['method'], int(x.get('size', x.get('training_size')))): x
                  for x in status.get('cells', [])}
    cells = []
    for cell in registration['cells']:
        key = (cell['dataset'], cell['method'], int(cell['training_size']))
        row = review_map.get(key, {})
        status_row = status_map.get(key, {})
        accepted = []
        for label in (
            'fit_review', 'runtime_execution_review', 'diagnostics_review',
            'development_report_review', 'development_report_execution_review',
            'development_year_bin_report_review', 'test_review', 'test_cohort_report_review',
            'test_pooled_report_review', 'test_report_execution_review', 'test_execution_review',
            'public_review', 'public_execution_review', 'public_truth_review',
            'six_budget_report_manager_acceptance', 'completion_review', 'cost_ledger_review',
            'growth_review', 'density_curve_report_review', 'density_curve_execution_review',
        ):
            if row.get(label) and Path(row[label]).is_file():
                accepted.append(label)
        accepted.extend([f'public_panel_{i+1}' for i in range(int(row.get('accepted_public_panels') or 0))]
                        if row.get('accepted_public_panels') is not None else [])
        accepted.extend([f'sealed_test_panel_{i+1}' for i in range(int(row.get('accepted_test_panels') or 0))]
                        if row.get('accepted_test_panels') is not None else [])
        missing = (missing_steps(cell, row, registration, diagnostics, reporting) if row else
                   ['root acceptance record absent from frozen reviews snapshot'])
        next_artifacts = registration_artifacts(key[0]) + evidence_path_fields(row) + fit_artifact(row)
        entry = {
            'dataset': key[0], 'method': key[1], 'training_size': key[2],
            'root_acceptance_status': row.get('status', 'not_recorded'),
            'completion_scope': row.get('completion_scope'),
            'completion_scope_caveat': ('accepted pilot only; larger registered sizes remain separate cells'
                                        if row.get('completion_scope') == 'pilot_only' else None),
            'accepted_evidence_count': len(accepted),
            'accepted_evidence': {
                'fit_review_present': bool(row.get('fit_review')),
                'accepted_public_panel_count': row.get('accepted_public_panels', 0),
                'accepted_sealed_test_panel_count': row.get('accepted_test_panels', 0),
                'accepted_review_families': accepted,
            },
            'missing_required_steps': missing,
            'blocked_or_deferred_reason': row.get('note') or status_row.get('note'),
            'next_reusable_artifacts': next_artifacts,
            'recent_cell_scheduler_receipts': candidate_scheduler_artifacts(status.get('jobs', []), key),
            'status_watcher_state': status_row.get('status'),
        }
        if row.get('panels'):
            entry['accepted_panel_summaries'] = [
                {'query_role': x.get('query_role'), 'panel': x.get('panel'),
                 **(artifact(x.get('summary_path')) or {})}
                for x in row['panels']
            ]
        cells.append(entry)

    job_receipts = []
    for path in (ROOT / 'jobs').rglob('receipt.json'):
        try:
            receipt = json.loads(path.read_text())
        except Exception:
            continue
        if not isinstance(receipt, dict) or not {'id', 'status'} <= receipt.keys():
            continue
        if receipt['status'] in ('complete', 'failed'):
            job_receipts.append((path, receipt))
    gpu_rows = [(p, r) for p, r in job_receipts if float(r.get('gpu_stage_seconds') or 0) > 0]
    gpu_seconds = sum(float(r.get('gpu_stage_seconds') or 0) for _, r in gpu_rows)
    gpu_by_status = Counter(r['status'] for _, r in gpu_rows)
    status_gpu_h = float(status.get('gpu_stage_hours', 0))

    cost_candidates = []
    for path in (ROOT / 'reports').glob('campaign-cost-ledger*review*.json'):
        try:
            candidate = json.loads(path.read_text())
        except Exception:
            continue
        if candidate.get('status') in ('passed', 'passed_with_reporting_limits'):
            cost_candidates.append((str(candidate.get('reviewed_utc', '')), path))
    cost_binding = None
    if cost_candidates:
        _, cost_path = max(cost_candidates)
        raw_cost = cost_path.read_bytes()
        cost_copy = evidence / 'campaign_cost_review.json'
        cost_copy.write_bytes(raw_cost)
        cost_binding = {
            **(artifact(cost_path) or {}),
            'snapshot_path': str(cost_copy),
        }
        snap['campaign_cost_review'] = {
            'source_path': str(cost_path), 'snapshot_path': str(cost_copy),
            'bytes': len(raw_cost), 'sha256': sha_bytes(raw_cost),
            'source_mtime_ns': cost_path.stat().st_mtime_ns,
        }

    def cell(key):
        return next(x for x in cells if (x['dataset'], x['method'], x['training_size']) == key)

    clip_timeout = []
    for path, receipt in job_receipts:
        if ('monet-clip-rowwise2m-public-source-search-v1' in str(path)
                and receipt.get('status') == 'failed'):
            clip_timeout.append({
                'scheduler_receipt': {'path': str(path), 'sha256': sha_file(path)},
                'job_id': receipt.get('id'), 'status': receipt.get('status'),
                'wall_seconds': receipt.get('wall_seconds'), 'reason': receipt.get('reason'),
                'expected_outputs': receipt.get('expected_outputs'),
            })
    highlights = {
        'clip_2m_public_search_timeout': clip_timeout,
        'wiki_4m_structural_shortage': {
            'reason': 'the exact registered proj_8m role is 364,962 rows short after family-disjoint allocation; train_4m cannot substitute for proj_8m',
            'review_cell': cell(('minilm-wikipedia-en', 'N2', 4_000_000)),
            'partial_role_audit': artifact(ROOT / 'reports/wiki-rowwise-partial-role-independent-audit-v1.json'),
        },
        'oa_3d_and_4m_partial': [cell(('openalex-denseon', m, n)) for m, n in (
            ('N3', 2_000_000), ('U3-d', 2_000_000), ('N2', 4_000_000),
            ('U2-d', 4_000_000), ('U2-n60', 4_000_000))],
        'mini_and_full_score_closure': [cell((d, m, 2_000_000))
            for d in ('minilm-mix', 'monet-dino-full')
            for m in ('N2', 'U2-d', 'U2-n60')],
    }
    return {
        'schema': 'benchmark-read-only-remaining-matrix-handoff-v2',
        'captured_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'resumable read-only status handoff; no matrix, board, score, or fit mutation',
        'registered_cell_count': len(registration['cells']),
        'snapshot_bindings': snap,
        'campaign_cost_review': cost_binding,
        'status_snapshot_updated_utc': status.get('updated_utc'),
        'reviews_snapshot_updated_utc': reviews.get('updated_utc'),
        'root_acceptance_status_counts': dict(Counter(x['root_acceptance_status'] for x in cells)),
        'cells': cells,
        'campaign_highlights': highlights,
        'registration_conditionals': {
            'development_year_bin': 'required only when the dataset declares a year bin in evaluation-freeze-v1 cohort fields (OpenAlex here)',
            'six_budget_comparison': 'required only for a method/dimension pair and training size declared in reporting-v1; 512K is below comparative_claim_min_training_rows',
            'completion_review': 'a passed review containing the exact dataset/method/size cell is authoritative and clears its registered required milestones; pilot scope is stated separately',
            'growth_stability_and_density': 'optional OpenAlex extensions remain separately visible in review artifacts; absence is not promoted to a required milestone for other cells',
            'comparison_completion': 'a passed development paired-budget execution closure and matching test report execution closure confirm comparisons; otherwise status is labeled pending, not absent',
            'cost': 'campaign-level receipt reconciliation is bound separately; missing per-cell legacy aliases are not treated as proof of missing cost evidence',
        },
        'gpu_reserved_wall_reconciliation': {
            'cap_hours': 18.0,
            'completed_failed_receipt_count': len(gpu_rows),
            'completed_failed_receipt_count_by_status': dict(gpu_by_status),
            'completed_failed_gpu_stage_seconds': gpu_seconds,
            'completed_failed_gpu_stage_hours': gpu_seconds / 3600,
            'status_snapshot_gpu_stage_hours': status_gpu_h,
            'remaining_cap_hours_from_receipts': 18.0 - gpu_seconds / 3600,
            'receipt_status_scope': 'Terminal complete/failed scheduler receipts with positive GPU-stage seconds, including failed reservations.',
            'reconciles_to_status_snapshot_within_1ms': abs(status_gpu_h * 3600 - gpu_seconds) < 0.001,
        },
        'scheduler_receipt_count': len(job_receipts),
        'notes': [
            'Acceptance status comes from the captured ROOT reviews snapshot; later artifacts are not labeled accepted without review.',
            'Per-cell optional extensions are included only when explicitly registered for that dataset/method/size.',
        ],
    }


def main() -> None:
    report = build_report()
    write_new(OUT / 'remaining-matrix-inventory-v2.json', report)


if __name__ == '__main__':
    main()
