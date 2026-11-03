"""Check score completion and exact witness bindings without launching work."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def guard(inventory_path: Path, score_spec_id: str, root: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    inventory = json.loads(inventory_path.read_text())
    matches = [x for x in inventory.get('jobs', []) if x.get('score_spec', {}).get('id') == score_spec_id]
    if len(matches) != 1:
        raise ValueError(f'expected one inventory entry for {score_spec_id}; got {len(matches)}')
    item = matches[0]
    score_spec_path = Path(item['score_spec']['path']).resolve()
    if sha(score_spec_path) != item['score_spec']['sha256']:
        raise ValueError('score spec digest mismatch')
    score_spec = json.loads(score_spec_path.read_text())
    if score_spec.get('id') != score_spec_id:
        raise ValueError('score spec ID mismatch')
    summary_path = Path(item['score_summary']['path']).resolve()
    if str(summary_path) not in score_spec.get('expected_outputs', []):
        raise ValueError('summary is not an expected score output')
    score_receipt_path = root / 'jobs' / score_spec_id / 'receipt.json'
    score_receipt = json.loads(score_receipt_path.read_text())
    if (score_receipt.get('id') != score_spec_id or score_receipt.get('status') != 'complete'
            or score_receipt.get('returncode') != 0
            or score_receipt.get('spec_sha256') != canonical_sha(score_spec)):
        raise ValueError('scheduler receipt does not attest exact successful score spec')
    if str(summary_path) not in score_receipt.get('expected_outputs', []) or not summary_path.is_file():
        raise ValueError('successful score receipt does not bind existing summary')
    summary_sha = sha(summary_path)
    if item['score_summary'].get('sha256') != summary_sha:
        raise ValueError('summary digest differs from inventory')
    witness_binding = item['witness_spec']
    witness_spec_path = Path(witness_binding['path']).resolve()
    if sha(witness_spec_path) != witness_binding['sha256']:
        raise ValueError('witness spec digest mismatch')
    witness_spec = json.loads(witness_spec_path.read_text())
    if witness_spec.get('id') != witness_binding.get('id'):
        raise ValueError('witness spec ID mismatch')
    witness_output = Path(item['witness_output']).resolve()
    if witness_spec.get('expected_outputs') != [str(witness_output)]:
        raise ValueError('witness output differs from expected output')
    argv = witness_spec.get('argv', [])
    if argv[argv.index('--summary') + 1] != str(summary_path):
        raise ValueError('witness does not consume exact completed score summary')
    if argv[argv.index('--out') + 1] != str(witness_output):
        raise ValueError('witness --out differs from bound output')
    if witness_output.exists() or (root / 'jobs' / witness_binding['id'] / 'receipt.json').exists():
        raise FileExistsError('witness output or scheduler receipt already exists')
    report = {
        'schema': 'scalar-witness-dependency-guard-v1', 'status': 'passed', 'failures': [],
        'inventory': {'path': str(inventory_path.resolve()), 'sha256': sha(inventory_path)},
        'score_spec': {'path': str(score_spec_path), 'sha256': sha(score_spec_path), 'id': score_spec_id},
        'score_receipt': {'path': str(score_receipt_path), 'sha256': sha(score_receipt_path)},
        'summary': {'path': str(summary_path), 'sha256': summary_sha},
        'witness_spec': {'path': str(witness_spec_path), 'sha256': sha(witness_spec_path), 'id': witness_binding['id']},
        'witness_output_absent': True,
        'witness_implementation': inventory['witness_implementation'],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write('\n')
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory', type=Path, required=True)
    p.add_argument('--score-spec-id', required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(guard(a.inventory, a.score_spec_id, a.root, a.output), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
