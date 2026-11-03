"""Verify exact public score dependencies, then run admitted scalar witnesses serially."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

from experiments.benchmark_20261019 import metrics_queue_controller_v3 as controller

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
REVIEWS = ROOT / 'reports/score-reviews'
CAMPAIGN = ROOT
INVENTORIES = [
    (REVIEWS / 'monet-dino-pca768-rowwise2m-U2-n60-public-score-job-inventory-v2.json',
     REVIEWS / 'monet-dino-pca768-rowwise2m-U2-n60-public-witness-inventory-v2.json'),
    (REVIEWS / 'jina-multilingual-rowwise2m-U2-d-public-score-job-inventory-v5.json',
     REVIEWS / 'jina-multilingual-rowwise2m-U2-d-public-witness-inventory-v5.json'),
]
GUARD = REVIEWS / 'pca-jina2m-public-witness-dependency-guard-v2.json'
REGISTRY_DIR = REVIEWS / 'metrics-queue-decisions'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def build_guard():
    checks = []
    witness_entries = []
    for score_inv_path, witness_inv_path in INVENTORIES:
        score_inv = read(score_inv_path)
        witness_inv = read(witness_inv_path)
        if score_inv.get('status') not in ('complete', 'staged_pending_manager_admission'):
            raise ValueError(f'unexpected score inventory status: {score_inv_path}')
        scores = {e['id']: e for e in score_inv['entries']}
        for w in witness_inv['entries']:
            s = scores.get(w['score_job_id'])
            if s is None:
                raise ValueError(f"score entry missing for {w['score_job_id']}")
            spec_path = Path(s['spec_path'])
            receipt_path = ROOT / 'jobs' / s['id'] / 'receipt.json'
            summary_path = Path(s['output'])
            if not all(p.is_file() for p in (spec_path, receipt_path, summary_path)):
                raise ValueError(f'missing score dependency for {s["id"]}')
            spec = read(spec_path)
            receipt = read(receipt_path)
            if sha(spec_path) != s['spec_sha256']:
                raise ValueError(f'score spec hash mismatch: {spec_path}')
            if spec.get('id') != s['id'] or str(summary_path) not in spec.get('expected_outputs', []):
                raise ValueError(f'score spec identity/output mismatch: {spec_path}')
            if (receipt.get('id') != s['id'] or receipt.get('status') != 'complete' or
                    receipt.get('returncode') != 0 or str(summary_path) not in receipt.get('expected_outputs', [])):
                raise ValueError(f'score receipt is not a successful exact dependency: {receipt_path}')
            witness_spec = Path(w['spec_path'])
            if not witness_spec.is_file() or sha(witness_spec) != w['spec_sha256']:
                raise ValueError(f'witness spec hash mismatch: {witness_spec}')
            ws = read(witness_spec)
            expected = ws.get('expected_outputs', [])
            if ws.get('id') != w['id'] or len(expected) != 1 or Path(expected[0]).exists():
                raise ValueError(f'witness ID/output mismatch or output already exists: {witness_spec}')
            check = {
                'score_job_id': s['id'], 'score_spec': {'path': str(spec_path), 'sha256': sha(spec_path)},
                'score_receipt': {'path': str(receipt_path), 'sha256': sha(receipt_path)},
                'score_summary': {'path': str(summary_path), 'sha256': sha(summary_path)},
                'witness_job_id': w['id'], 'witness_spec': {'path': str(witness_spec), 'sha256': sha(witness_spec)},
                'witness_outputs_absent': [str(Path(p)) for p in expected], 'status': 'passed',
            }
            checks.append(check)
            witness_entries.append((witness_spec, w['id']))
    guard = {
        'schema': 'public-witness-dependency-guard-v1', 'status': 'passed',
        'captured_utc': datetime.now(timezone.utc).isoformat(),
        'inventory_bindings': [{'score_inventory': {'path': str(p), 'sha256': sha(p)},
                                'witness_inventory': {'path': str(w), 'sha256': sha(w)}} for p, w in INVENTORIES],
        'checks': checks,
    }
    GUARD.parent.mkdir(parents=True, exist_ok=True)
    with GUARD.open('x') as f:
        json.dump(guard, f, indent=2, sort_keys=True); f.write('\n')
    return witness_entries


def launch_all(entries):
    for spec_path, job_id in entries:
        live = controller.discover_live_jobs()
        live_ids = [j['id'] for j in live]
        registry = {
            'schema': controller.SCHEMA, 'campaign_root': str(CAMPAIGN), 'candidate_id': job_id,
            'metrics_owned_job_ids': [job_id], 'metrics_active_job_ids': [],
            'expected_live_scheduler_ids': live_ids,
            'metrics_caps': {'threads': 10, 'memory_gib': 20.0},
            'global_caps': {'threads': 24, 'memory_gib': 88.0},
            'required_guard_reports': [str(GUARD)],
        }
        reg_path = REGISTRY_DIR / f'{job_id}.registry.json'
        if reg_path.exists(): raise FileExistsError(reg_path)
        with reg_path.open('x') as f: json.dump(registry, f, indent=2, sort_keys=True); f.write('\n')
        decision = REGISTRY_DIR / f'{job_id}.decision.json'
        result = controller.execute(spec_path, reg_path, decision)
        print(json.dumps(result, sort_keys=True), flush=True)
        if result['scheduler_returncode']:
            raise SystemExit(result['scheduler_returncode'])


def main():
    entries = build_guard()
    print(json.dumps({'guard_path': str(GUARD), 'guard_sha256': sha(GUARD), 'witness_count': len(entries)}, sort_keys=True), flush=True)
    if '--guard-only' not in sys.argv:
        launch_all(entries)


if __name__ == '__main__':
    main()
