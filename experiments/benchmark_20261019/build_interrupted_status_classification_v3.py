#!/usr/bin/env python3
"""Bind the interrupted watcher bucket omitted from the v10 reconciliation."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
SOURCE = ROOT / 'reports/score-reviews/metrics-full-dino-U2d-dev-launch-reconciliation-v2.json'
SOURCE_SHA = '4b9790666446ba7521969395e6b80f61d82ba7e9062c61c4d2a34365626e9295'
JOB_ID = 'monet-dino-full-rowwise2m-U2-d-dev_queries-ref_train_2m-score-dev-v2'


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_bound(path: Path, expected_sha: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    path = path.resolve()
    digest = sha(path)
    if expected_sha is not None and digest != expected_sha:
        raise ValueError(f'hash mismatch for {path}')
    value = json.loads(path.read_text())
    return value, {'path': str(path), 'sha256': digest}


def build(reconciliation_path: Path, output_path: Path) -> dict[str, Any]:
    output_path = output_path.resolve()
    if output_path.exists():
        raise FileExistsError(output_path)
    reconciliation, recon_ref = read_bound(reconciliation_path)
    source, source_ref = read_bound(SOURCE, SOURCE_SHA)
    if reconciliation.get('schema') != 'latent-basemap-cost-ledger-v10-all-attempt-reconciliation-v1':
        raise ValueError('unexpected v10 reconciliation schema')

    captured = reconciliation.get('inputs', {}).get('captured_status_snapshot', {})
    snapshot_path = Path(captured.get('path', ''))
    snapshot, snapshot_ref = read_bound(snapshot_path, captured.get('sha256'))
    watcher = reconciliation.get('current_status_watcher', {})
    counts_field = watcher.get('job_counts_field', {})
    counts_records = watcher.get('job_record_counts', {})
    differences = {key: counts_field.get(key, 0) - counts_records.get(key, 0)
                   for key in set(counts_field) | set(counts_records)
                   if counts_field.get(key, 0) != counts_records.get(key, 0)}
    if differences != {'interrupted': 1} or watcher.get('job_record_counts_match_field') is not False:
        raise ValueError(f'expected exactly one interrupted status-bucket difference, found {differences}')
    matching = [job for job in snapshot.get('jobs', []) if job.get('id') == JOB_ID]
    if len(matching) != 1 or matching[0].get('status') != 'interrupted':
        raise ValueError('captured status snapshot does not bind exactly one interrupted job')
    attempt = source.get('train_job_reconciliation', {})
    if attempt.get('scheduler_id') != JOB_ID or attempt.get('attempt_classification') != 'interrupted_unaccepted':
        raise ValueError('independent interruption review differs from captured job')

    result = {
        'schema': 'manager-interrupted-status-classification-v1',
        'status': 'verified_status_bucket_exception',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': ('The v10 reconciliation aggregates complete, failed, running, and deferred '
                  'statuses. The captured watcher includes one separate interrupted record; '
                  'count equality is false and is not claimed.'),
        'reconciliation': recon_ref,
        'captured_status_snapshot': {**snapshot_ref, 'updated_utc': snapshot.get('updated_utc')},
        'bucket_counts': {
            'watcher_job_counts_field': counts_field,
            'reconciler_job_record_counts': counts_records,
            'match': False,
            'difference': differences,
        },
        'interrupted_job': {
            'job_id': JOB_ID,
            'captured_watcher_status': matching[0].get('status'),
            'watcher_wall_seconds': matching[0].get('wall_seconds'),
            'ledger_cutoff_classification': 'running_without_terminal_receipt',
            'independent_interruption_review': source_ref,
            'terminal_runtime_inferred': False,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--reconciliation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = build(args.reconciliation, args.output)
    print(json.dumps({'status': result['status'], 'output': str(args.output.resolve()),
                      'reconciliation_sha256': result['reconciliation']['sha256']}, sort_keys=True))


if __name__ == '__main__':
    main()
