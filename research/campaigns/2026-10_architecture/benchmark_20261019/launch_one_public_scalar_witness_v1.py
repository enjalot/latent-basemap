"""Guard and launch exactly one admitted public scalar witness.

Each invocation makes one fresh live-process decision through queue controller
v3; callers must not run concurrent instances.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from experiments.benchmark_20261019.guard_public_scalar_witness_inventory_v1 import run as guard_public
from experiments.benchmark_20261019.metrics_queue_controller_v3 import discover_live_jobs, execute

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
METRIC_PREFIXES = (
    'jina-fineweb-rowwise2m-U2-n60-',
    'jina-fineweb-rowwise2m-N2-',
    'openalex-rowwise4m-N2-',
    'monet-dino-pca768-rowwise2m-N2-',
    'monet-dino-pca768-rowwise2m-U2-n60-',
    'minilm-wikipedia-en-rowwise2m-U2-n60-',
    'monet-dino-pca768-rowwise2m-U2-d-',
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def launch(score_inventory: Path, witness_inventory: Path, score_id: str,
           output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=False)
    guard_report = output_dir / 'dependency-guard.json'
    guard_public(score_inventory, witness_inventory, score_id, ROOT, guard_report)
    witness_doc = json.loads(witness_inventory.read_text())
    entries = [x for x in witness_doc['entries'] if x['score_job_id'] == score_id]
    if len(entries) != 1:
        raise ValueError(f'expected exactly one witness for {score_id}')
    entry = entries[0]
    spec_path = Path(entry['spec_path']).resolve()
    spec = json.loads(spec_path.read_text())
    candidate = str(spec['id'])
    live = discover_live_jobs()
    owned = [x['id'] for x in live if x['id'].startswith(METRIC_PREFIXES)]
    owned.append(candidate)
    registry = {
        'schema': 'metrics-queue-registry-v3',
        'campaign_root': str(ROOT),
        'candidate_id': candidate,
        'metrics_owned_job_ids': owned,
        'metrics_active_job_ids': [x['id'] for x in live if x['id'] in owned],
        'expected_live_scheduler_ids': [x['id'] for x in live],
        'metrics_caps': {'threads': 10, 'memory_gib': 20.0},
        'global_caps': {'threads': 24, 'memory_gib': 88.0},
        'required_guard_reports': [str(guard_report)],
    }
    registry_path = output_dir / 'queue-registry.json'
    registry_path.write_text(json.dumps(registry, indent=2, sort_keys=True) + '\n')
    decision_path = output_dir / 'prelaunch-decision.json'
    result = execute(spec_path, registry_path, decision_path)
    receipt_path = ROOT / 'jobs' / candidate / 'receipt.json'
    if not receipt_path.is_file():
        raise RuntimeError(f'scheduler returned before a terminal receipt was visible: {candidate}')
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('status') != 'complete' or receipt.get('returncode') != 0:
        raise RuntimeError(f'witness did not complete successfully: {candidate}')
    return {
        'schema': 'public-scalar-witness-launch-v1',
        'status': 'complete',
        'score_inventory': {'path': str(score_inventory.resolve()), 'sha256': sha(score_inventory)},
        'witness_inventory': {'path': str(witness_inventory.resolve()), 'sha256': sha(witness_inventory)},
        'score_id': score_id,
        'witness_id': candidate,
        'guard': {'path': str(guard_report.resolve()), 'sha256': sha(guard_report)},
        'scheduler_receipt': {'path': str(receipt_path), 'sha256': sha(receipt_path), 'returncode': 0},
        'output_path': entry['output'],
        'output_sha256': sha(Path(entry['output'])),
        'prelaunch_decision': {'path': str(decision_path), 'sha256': sha(decision_path)},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--score-inventory', type=Path, required=True)
    p.add_argument('--witness-inventory', type=Path, required=True)
    p.add_argument('--score-id', required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(launch(a.score_inventory, a.witness_inventory, a.score_id, a.output_dir), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
