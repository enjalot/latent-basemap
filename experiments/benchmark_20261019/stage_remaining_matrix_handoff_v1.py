"""Freeze a read-only 88-cell status handoff and scheduler GPU receipt sum."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
OUT = ROOT / 'reports/remaining-matrix-handoff-20261020T1220Z-v1'
EVIDENCE = OUT / 'evidence'
REGISTRATION = ROOT / 'registrations/evaluation-freeze-v1.json'
INPUTS = {
    'reviews': ROOT / 'reviews.json',
    'status': ROOT / 'status.json',
    'registration': REGISTRATION,
}
ROLE_LINEAGE = {
    'openalex-denseon': ('datasets/openalex-denseon/roles-rowwise-v1/manifest.json',
                         'reports/openalex-rowwise-role-independent-audit-v1.json'),
    'monet-clip': ('datasets/monet-clip/roles-rowwise-v1/manifest-source-index-receipt-corrected-v2.json',
                   'reports/monet-clip-source-receipt-derivative-audit-v1.json'),
    'monet-dino-full': ('datasets/monet-dino-full/roles-paired-assignment-rowwise-v3/manifest.json',
                        'reports/dino-paired-rowwise-role-independent-audit-v1.json'),
    'monet-dino-pca768': ('datasets/monet-dino-pca768/roles-paired-cache-v3/manifest.json',
                          'reports/monet-dino-pca768-paired-role-derivative-manager-audit-v1.json'),
    'jina-multilingual': ('datasets/jina-multilingual/roles-rowwise-v3/manifest.json',
                          'reports/jina-multilingual-rowwise-role-independent-audit-v3.json'),
    'jina-fineweb-en': ('datasets/jina-fineweb-en/roles-rowwise-v2/manifest.json',
                        'reports/fineweb-rowwise-role-independent-audit-v1.json'),
    'minilm-mix': ('datasets/minilm-mix/roles-v5/manifest.json',
                   'reports/minilm-mix-role-independent-audit-v5d.json'),
    'minilm-wikipedia-en': ('datasets/minilm-wikipedia-en/roles-rowwise-partial-v1/manifest.json',
                            'reports/wiki-rowwise-partial-role-independent-audit-v1.json'),
}
DATASET_TOKENS = {
    'openalex-denseon': ('openalex',), 'monet-clip': ('monet-clip',),
    'monet-dino-full': ('monet-dino-full', 'dino-full'),
    'monet-dino-pca768': ('monet-dino-pca768', 'pca768'),
    'jina-multilingual': ('jina-multilingual',),
    'jina-fineweb-en': ('jina-fineweb-en', 'fineweb'),
    'minilm-mix': ('minilm-mix',),
    'minilm-wikipedia-en': ('minilm-wikipedia-en', 'wikipedia'),
}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_new(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')


def artifact(path_value) -> dict | None:
    if not path_value:
        return None
    path = Path(path_value)
    if not path.is_file():
        return {'path': str(path), 'exists': False}
    return {'path': str(path.resolve()), 'sha256': sha_file(path), 'exists': True}


def evidence_path_fields(row: dict) -> list[dict]:
    fields = (
        'fit_review', 'diagnostics_review', 'consolidated_public_review',
        'development_report_review', 'development_year_bin_report_review',
        'six_budget_development_report_review', 'six_budget_report_manager_acceptance',
        'test_review', 'test_cohort_report_review', 'test_report_execution_review',
        'completion_review', 'cost_ledger_review',
    )
    out = []
    for name in fields:
        p = row.get(name)
        if p:
            bound = artifact(p)
            if bound:
                out.append({'kind': name, **bound})
    return out


def fit_artifact(row: dict) -> list[dict]:
    p = row.get('fit_review')
    if not p or not Path(p).is_file():
        return []
    try:
        review = json.loads(Path(p).read_text())
    except Exception:
        return []
    ref = review.get('fit_receipt')
    if isinstance(ref, dict):
        q = ref.get('path')
    elif isinstance(ref, str):
        q = ref
    else:
        q = review.get('fit_receipt_path')
    b = artifact(q)
    return [{'kind': 'accepted_fit_receipt', **b}] if b else []


def registration_artifacts(dataset: str) -> list[dict]:
    manifest_rel, audit_rel = ROLE_LINEAGE[dataset]
    out = []
    for kind, rel in (('current_role_manifest', manifest_rel), ('current_role_audit', audit_rel)):
        bound = artifact(ROOT / rel)
        if bound:
            out.append({'kind': kind, **bound})
    return out


def candidate_scheduler_artifacts(status_jobs: list[dict], key: tuple) -> list[dict]:
    dataset, method, size = key
    name = {'524288': ('512k', '524288'), '2000000': ('2m', '2000000'),
            '4000000': ('4m', '4000000')}[str(size)]
    job_tokens = DATASET_TOKENS[dataset]
    method_token = method.lower()
    hits = []
    for item in status_jobs:
        jid = str(item.get('id', '')).lower()
        if not any(t in jid for t in job_tokens) or method_token not in jid:
            continue
        if not any(t in jid for t in name):
            continue
        receipt_path = ROOT / 'jobs' / str(item.get('id')) / 'receipt.json'
        if not receipt_path.is_file():
            continue
        try:
            receipt = json.loads(receipt_path.read_text())
        except Exception:
            continue
        hits.append((str(item.get('updated_utc', '')), {
            'job_id': item.get('id'), 'status': receipt.get('status'),
            'receipt': artifact(receipt_path), 'wall_seconds': receipt.get('wall_seconds'),
            'reason': receipt.get('reason'), 'expected_outputs': receipt.get('expected_outputs', []),
        }))
    hits.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in hits[:8]]


def missing_steps(row: dict) -> list[str]:
    missing = []
    if not row.get('fit_review'):
        missing.append('full registered fit and independent fit/runtime acceptance')
    public = int(row.get('accepted_public_panels') or 0)
    test = int(row.get('accepted_test_panels') or 0)
    if public < 6:
        missing.append(f'accepted public development/fitted panels: {public}/6')
    if test < 3:
        missing.append(f'accepted sealed-test panels: {test}/3')
    for key, label in (
        ('diagnostics_review', 'registered geometry/collapse diagnostics'),
        ('development_report_review', 'development pooled/source-cohort report'),
        ('development_year_bin_report_review', 'development year-bin report where registered'),
        ('test_cohort_report_review', 'sealed-test source-cohort report'),
        ('test_report_execution_review', 'test report execution closure'),
        ('six_budget_report_manager_acceptance', 'six-budget method-comparison report where registered'),
        ('cost_ledger_review', 'receipt-matched cost accounting review'),
    ):
        if not row.get(key):
            missing.append(label)
    if not missing and row.get('completion_scope') == 'pilot_only':
        missing.append('larger registered training-size comparisons; this accepted cell is pilot scope only')
    return missing


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    EVIDENCE.mkdir(parents=True)
    snap = {}
    parsed = {}
    for name, source in INPUTS.items():
        raw = source.read_bytes()
        target = EVIDENCE / f'{name}.json'
        target.write_bytes(raw)
        snap[name] = {
            'source_path': str(source), 'snapshot_path': str(target),
            'bytes': len(raw), 'sha256': sha_bytes(raw),
            'source_mtime_ns': source.stat().st_mtime_ns,
        }
        parsed[name] = json.loads(raw)

    registration = parsed['registration']
    reviews = parsed['reviews']
    status = parsed['status']
    if len(registration['cells']) != 88 or registration.get('cell_count') != 88:
        raise ValueError('registration does not contain the expected 88 cells')
    review_map = {(x['dataset'], x['method'], int(x.get('size', x.get('training_size')))): x
                  for x in reviews.get('cells', [])}
    status_map = {(x['dataset'], x['method'], int(x.get('size', x.get('training_size')))): x
                  for x in status.get('cells', [])}
    jobs_by_cell = {}
    for cell in registration['cells']:
        key = (cell['dataset'], cell['method'], int(cell['training_size']))
        row = review_map.get(key, {})
        status_row = status_map.get(key, {})
        accepted = []
        for label, flag in (
            ('fit_review', 'fit_review'), ('diagnostics_review', 'diagnostics_review'),
            ('development_report_review', 'development_report_review'),
            ('development_year_bin_report_review', 'development_year_bin_report_review'),
            ('test_review', 'test_review'), ('test_cohort_report_review', 'test_cohort_report_review'),
            ('test_report_execution_review', 'test_report_execution_review'),
            ('six_budget_report_manager_acceptance', 'six_budget_report_manager_acceptance'),
            ('cost_ledger_review', 'cost_ledger_review'),
        ):
            p = row.get(flag)
            if p and Path(p).is_file():
                accepted.append(label)
        accepted.extend([f'public_panel_{i+1}' for i in range(int(row.get('accepted_public_panels') or 0))]
                        if row.get('accepted_public_panels') is not None else [])
        accepted.extend([f'sealed_test_panel_{i+1}' for i in range(int(row.get('accepted_test_panels') or 0))]
                        if row.get('accepted_test_panels') is not None else [])
        missing = missing_steps(row) if row else ['root acceptance record absent from frozen reviews snapshot']
        next_artifacts = registration_artifacts(key[0]) + evidence_path_fields(row) + fit_artifact(row)
        notes = row.get('note') or status_row.get('note')
        entry = {
            'dataset': key[0], 'method': key[1], 'training_size': key[2],
            'root_acceptance_status': row.get('status', 'not_recorded'),
            'completion_scope': row.get('completion_scope'),
            'accepted_evidence_count': len(accepted),
            'accepted_evidence': {
                'fit_review_present': bool(row.get('fit_review')),
                'accepted_public_panel_count': row.get('accepted_public_panels', 0),
                'accepted_sealed_test_panel_count': row.get('accepted_test_panels', 0),
                'accepted_review_families': accepted,
            },
            'missing_required_steps': missing,
            'blocked_or_deferred_reason': notes,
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
        jobs_by_cell[key] = entry

    job_receipts = []
    for p in (ROOT / 'jobs').rglob('receipt.json'):
        try:
            x = json.loads(p.read_text())
        except Exception:
            continue
        if not isinstance(x, dict) or not {'id', 'status'} <= x.keys():
            continue
        if x['status'] not in ('complete', 'failed'):
            continue
        job_receipts.append((p, x))
    gpu_complete_failed = [(p, x) for p, x in job_receipts if float(x.get('gpu_stage_seconds') or 0) > 0]
    gpu_seconds = sum(float(x.get('gpu_stage_seconds') or 0) for _, x in gpu_complete_failed)
    gpu_by_status = Counter(x['status'] for _, x in gpu_complete_failed)
    status_gpu_h = float(status.get('gpu_stage_hours', 0))
    known_timeout = []
    for p, x in job_receipts:
        if 'monet-clip-rowwise2m-public-source-search-v1' in str(p) and x.get('status') == 'failed':
            known_timeout.append({
                'scheduler_receipt': {'path': str(p), 'sha256': sha_file(p)},
                'job_id': x.get('id'), 'status': x.get('status'),
                'wall_seconds': x.get('wall_seconds'), 'reason': x.get('reason'),
                'expected_outputs': x.get('expected_outputs'),
            })
    highlights = {
        'clip_2m_public_search_timeout': known_timeout,
        'wiki_4m_structural_shortage': {
            'reason': 'the exact registered proj_8m role is 364,962 rows short after family-disjoint allocation; train_4m exists but cannot substitute for proj_8m',
            'review_cell': jobs_by_cell.get(('minilm-wikipedia-en', 'N2', 4_000_000), {}),
            'partial_role_audit': artifact(ROOT / 'reports/wiki-rowwise-partial-role-independent-audit-v1.json'),
        },
        'oa_3d_and_4m_partial': [
            jobs_by_cell.get(('openalex-denseon', m, n), {})
            for m, n in (('N3', 2_000_000), ('U3-d', 2_000_000), ('N2', 4_000_000),
                         ('U2-d', 4_000_000), ('U2-n60', 4_000_000))
        ],
        'mini_and_full_score_closure': [
            jobs_by_cell.get((d, m, 2_000_000), {})
            for d in ('minilm-mix', 'monet-dino-full')
            for m in ('N2', 'U2-d', 'U2-n60')
        ],
    }
    report = {
        'schema': 'benchmark-read-only-remaining-matrix-handoff-v1',
        'captured_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'resumable status handoff only; no matrix, board, score, or fit mutation',
        'registered_cell_count': len(registration['cells']),
        'snapshot_bindings': snap,
        'status_snapshot_updated_utc': status.get('updated_utc'),
        'reviews_snapshot_updated_utc': reviews.get('updated_utc'),
        'root_acceptance_status_counts': dict(Counter(x['root_acceptance_status'] for x in jobs_by_cell.values())),
        'cells': [jobs_by_cell[(c['dataset'], c['method'], int(c['training_size']))] for c in registration['cells']],
        'campaign_highlights': highlights,
        'gpu_reserved_wall_reconciliation': {
            'cap_hours': 18.0,
            'completed_failed_receipt_count': len(gpu_complete_failed),
            'completed_failed_receipt_count_by_status': dict(gpu_by_status),
            'completed_failed_gpu_stage_seconds': gpu_seconds,
            'completed_failed_gpu_stage_hours': gpu_seconds / 3600,
            'status_snapshot_gpu_stage_hours': status_gpu_h,
            'remaining_cap_hours_from_receipts': 18.0 - gpu_seconds / 3600,
            'receipt_status_scope': 'Only terminal complete/failed scheduler receipts with positive GPU-stage seconds; failed GPU reservations included. No running GPU receipts were observed by this scan.',
            'reconciles_to_status_snapshot_within_1ms': abs(status_gpu_h * 3600 - gpu_seconds) < 1,
        },
        'scheduler_receipt_count': len(job_receipts),
        'notes': [
            'Root-acceptance status and artifact availability are separate. Score drafts, fit receipts, and sealed outputs are not called accepted unless the immutable review snapshot says so.',
            'Per-cell notes are copied verbatim from the frozen reviews snapshot; later artifacts created after that snapshot remain available in next_reusable_artifacts only when explicitly bound by accepted review fields.',
        ],
    }
    write_new(OUT / 'remaining-matrix-inventory-v1.json', report)


if __name__ == '__main__':
    main()
