#!/usr/bin/env python3
"""Bind the interrupted Full-DINO train attempt's sampled lower bound separately."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
RECON = ROOT / 'reports/score-reviews/metrics-full-dino-U2d-dev-launch-reconciliation-v2.json'
RESOURCES = ROOT / 'jobs/monet-dino-full-rowwise2m-U2-d-dev_queries-ref_train_2m-score-dev-v2/resources.jsonl'
RECON_SHA = '4b9790666446ba7521969395e6b80f61d82ba7e9062c61c4d2a34365626e9295'
RESOURCES_SHA = '60790372407d5cd8624f9f8559f447d2feefd53c2d9afbe550f54738fea8adc0'


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    rec_bytes = RECON.read_bytes()
    samples_bytes = RESOURCES.read_bytes()
    if sha(rec_bytes) != RECON_SHA or sha(samples_bytes) != RESOURCES_SHA:
        raise ValueError('source reconciliation or sample log changed')
    rec = json.loads(rec_bytes)
    attempt = rec.get('train_job_reconciliation', {})
    sample_ref = attempt.get('resource_samples', {})
    if (attempt.get('attempt_classification') != 'interrupted_unaccepted' or
            attempt.get('terminal_receipt_present') is not False or
            sample_ref.get('path') != str(RESOURCES) or sample_ref.get('sha256') != RESOURCES_SHA or
            sample_ref.get('sample_count') != 51):
        raise ValueError('interrupted attempt classification/sample binding mismatch')
    result = {
        'schema': 'manager-interrupted-sampled-lower-bound-v1',
        'status': 'verified_sampled_lower_bound_only',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Observed resource sample lower bound for one interrupted unaccepted Full-DINO 2M U2-d dev train-reference score. No terminal runtime or completed score is inferred.',
        'attempt': {
            'scheduler_id': attempt.get('scheduler_id'),
            'classification': attempt.get('attempt_classification'),
            'state_says': attempt.get('state_says'),
            'terminal_receipt_present': False,
            'expected_summary_present': attempt.get('expected_summary_present'),
            'included_in_complete_failed_actuals': False,
            'charged_cost_note': 'The attempt remains present in scheduler/ledger accounting where measured; these sample observations are not added to terminal complete/failed receipt totals.',
        },
        'resource_samples': {
            'path': str(RESOURCES), 'sha256': RESOURCES_SHA,
            'sample_count': sample_ref['sample_count'],
            'first_sample_utc': sample_ref.get('first_sample_utc'),
            'last_sample_utc': sample_ref.get('last_sample_utc'),
            'last_observed_elapsed_seconds': sample_ref['last_observed_elapsed_seconds'],
            'max_sampled_rss_bytes': sample_ref['max_sampled_rss_bytes'],
            'interpretation': sample_ref.get('interpretation'),
        },
        'source_reconciliation': {'path': str(RECON), 'sha256': RECON_SHA},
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
                      'resource_log_sha256': result['resource_samples']['sha256']}, sort_keys=True))


if __name__ == '__main__':
    main()
