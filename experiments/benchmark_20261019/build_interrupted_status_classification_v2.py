#!/usr/bin/env python3
"""Explain the one interrupted watcher status omitted by the v10 status buckets."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
RECON = ROOT / 'reports/campaign-cost-ledger-v10-all-attempt-reconciliation-v11.json'
SOURCE = ROOT / 'reports/score-reviews/metrics-full-dino-U2d-dev-launch-reconciliation-v2.json'
RECON_SHA = 'fe92c5197c261e4820bcd5883d6874682a8b7c30f46d8d0257579f74ebf45368'
SOURCE_SHA = '4b9790666446ba7521969395e6b80f61d82ba7e9062c61c4d2a34365626e9295'
JOB_ID = 'monet-dino-full-rowwise2m-U2-d-dev_queries-ref_train_2m-score-dev-v2'


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    recon_bytes, source_bytes = RECON.read_bytes(), SOURCE.read_bytes()
    if sha(recon_bytes) != RECON_SHA or sha(source_bytes) != SOURCE_SHA:
        raise ValueError('classification source evidence changed')
    recon, source = json.loads(recon_bytes), json.loads(source_bytes)
    snapshot_ref = recon.get('inputs', {}).get('captured_status_snapshot', {})
    snapshot_path = Path(snapshot_ref.get('path', ''))
    snapshot_bytes = snapshot_path.read_bytes()
    if sha(snapshot_bytes) != snapshot_ref.get('sha256'):
        raise ValueError('captured status snapshot SHA mismatch')
    status = json.loads(snapshot_bytes)
    watcher = recon.get('current_status_watcher', {})
    counts_field = watcher.get('job_counts_field', {})
    counts_records = watcher.get('job_record_counts', {})
    if (watcher.get('job_record_counts_match_field') is not False or
            counts_field.get('interrupted') != 1 or 'interrupted' in counts_records):
        raise ValueError('expected exactly one interrupted watcher record omitted from v10 status buckets')
    matching = [job for job in status.get('jobs', []) if job.get('id') == JOB_ID]
    if len(matching) != 1 or matching[0].get('status') != 'interrupted':
        raise ValueError('captured status snapshot does not bind exactly one interrupted job')
    attempt = source.get('train_job_reconciliation', {})
    if attempt.get('scheduler_id') != JOB_ID or attempt.get('attempt_classification') != 'interrupted_unaccepted':
        raise ValueError('historical interruption reconciliation differs from captured interrupted job')
    result = {
        'schema': 'manager-interrupted-status-classification-v1',
        'status': 'verified_status_bucket_exception',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'The v10 reconciler reports aggregate job counts for its complete/failed/running/deferred buckets. The captured watcher additionally has one interrupted record; therefore job-count equality is explicitly false and must not be claimed.',
        'reconciliation': {'path': str(RECON), 'sha256': RECON_SHA},
        'captured_status_snapshot': {'path': str(snapshot_path.resolve()), 'sha256': snapshot_ref['sha256'],
                                     'updated_utc': status.get('updated_utc')},
        'bucket_counts': {'watcher_job_counts_field': counts_field,
                          'reconciler_job_record_counts': counts_records,
                          'match': False, 'difference': {'interrupted': 1}},
        'interrupted_job': {
            'job_id': JOB_ID, 'captured_watcher_status': matching[0].get('status'),
            'watcher_wall_seconds': matching[0].get('wall_seconds'),
            'ledger_cutoff_classification': 'running_without_terminal_receipt',
            'independent_interruption_review': {'path': str(SOURCE), 'sha256': SOURCE_SHA},
            'terminal_runtime_inferred': False,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = build(args.output)
    print(json.dumps({'status': result['status'], 'output': str(args.output.resolve()),
                      'reconciliation_sha256': result['reconciliation']['sha256']}, sort_keys=True))


if __name__ == '__main__':
    main()
