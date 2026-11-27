"""Guard a public scalar witness against its exact completed score job.

The enclosing scheduler spec should reserve two CPUs: one for this waiting
controller and one free affinity slot for the nested one-CPU witness scheduler.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_spec_sha(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def launch(score_inventory_path: Path, witness_inventory_path: Path, score_spec_id: str,
           campaign_root: Path) -> int:
    scores = json.loads(score_inventory_path.read_text())
    witnesses = json.loads(witness_inventory_path.read_text())
    matches = [entry for entry in scores.get('entries', []) if entry.get('id') == score_spec_id]
    if len(matches) != 1:
        raise ValueError(f'expected one score inventory entry for {score_spec_id}; found {len(matches)}')
    score_entry = matches[0]
    score_spec_path = Path(score_entry['spec_path'])
    if sha(score_spec_path) != score_entry['spec_sha256']:
        raise ValueError('bound score spec bytes changed')
    score_spec = json.loads(score_spec_path.read_text())
    if score_spec.get('id') != score_spec_id:
        raise ValueError('bound score spec id mismatch')
    summary_path = Path(score_entry['output'])
    if str(summary_path) not in score_spec.get('expected_outputs', []):
        raise ValueError('summary is not declared by exact score spec')
    receipt_path = campaign_root / 'jobs' / score_spec_id / 'receipt.json'
    if not receipt_path.is_file():
        raise FileNotFoundError(f'score scheduler receipt missing: {receipt_path}')
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get('id') != score_spec_id or receipt.get('status') != 'complete'
            or receipt.get('returncode') != 0
            or receipt.get('spec_sha256') != canonical_spec_sha(score_spec)):
        raise ValueError('score receipt is not complete for exact bound score spec')
    if str(summary_path) not in receipt.get('expected_outputs', []) or not summary_path.is_file():
        raise ValueError('bound summary missing or unattested by score receipt')

    wm = [entry for entry in witnesses.get('entries', []) if entry.get('score_job_id') == score_spec_id]
    if len(wm) != 1:
        raise ValueError(f'expected one witness entry for {score_spec_id}; found {len(wm)}')
    witness_entry = wm[0]
    witness_spec_path = Path(witness_entry['spec_path'])
    if sha(witness_spec_path) != witness_entry['spec_sha256']:
        raise ValueError('bound witness spec bytes changed')
    witness_spec = json.loads(witness_spec_path.read_text())
    witness_id = witness_entry['id']
    if witness_spec.get('id') != witness_id:
        raise ValueError('bound witness spec id mismatch')
    witness_output = Path(witness_entry['output'])
    if str(witness_output) not in witness_spec.get('expected_outputs', []):
        raise ValueError('witness output is not declared by exact witness spec')
    if witness_output.exists() or (campaign_root / 'jobs' / witness_id / 'receipt.json').exists():
        raise FileExistsError('witness output or receipt already exists; refusing duplicate')

    print(json.dumps({
        'status': 'dependency_guard_passed',
        'score_spec': {'id': score_spec_id, 'path': str(score_spec_path), 'sha256': sha(score_spec_path)},
        'score_receipt': {'path': str(receipt_path), 'sha256': sha(receipt_path)},
        'summary': {'path': str(summary_path), 'sha256': sha(summary_path)},
        'witness_spec': {'id': witness_id, 'path': str(witness_spec_path), 'sha256': sha(witness_spec_path)},
        'witness_output': str(witness_output),
    }, sort_keys=True), flush=True)
    return subprocess.run([sys.executable, '-m', 'experiments.benchmark_20261019.scheduler',
                           '--root', str(campaign_root), '--spec', str(witness_spec_path)],
                          check=False).returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--score-inventory', required=True)
    parser.add_argument('--witness-inventory', required=True)
    parser.add_argument('--score-spec-id', required=True)
    parser.add_argument('--root', required=True)
    args = parser.parse_args()
    raise SystemExit(launch(Path(args.score_inventory), Path(args.witness_inventory),
                            args.score_spec_id, Path(args.root)))


if __name__ == '__main__':
    main()
