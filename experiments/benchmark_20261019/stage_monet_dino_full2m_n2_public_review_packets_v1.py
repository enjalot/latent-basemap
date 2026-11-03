"""Stage Full-DINO retry44g N2 public score review inputs from terminal jobs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
REV = ROOT / 'reports/score-reviews'
SCORES = REV / 'monet-dino-full-rowwise2m-N2-retry44g-public-score-job-inventory-v1.json'
WITNESSES = REV / 'monet-dino-full-rowwise2m-N2-retry44g-public-witness-inventory-v1.json'
OUT = REV / 'monet-dino-full-rowwise2m-N2-retry44g-public-review-packets-v1'
PANELS = ('ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m')
ROLES = ('dev_queries', 'fitted_train_prefix4096')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind(path: Path) -> dict[str, str]:
    path = path.resolve()
    return {'path': str(path), 'sha256': sha(path)}


def write_new(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    score_inventory = json.loads(SCORES.read_text())
    witness_inventory = json.loads(WITNESSES.read_text())
    if (score_inventory.get('dataset_id') != 'monet-dino-full'
            or score_inventory.get('method') != 'N2'
            or score_inventory.get('training_rows') != 2_000_000
            or witness_inventory.get('dataset_id') != 'monet-dino-full'
            or witness_inventory.get('method') != 'N2'
            or witness_inventory.get('training_rows') != 2_000_000):
        raise ValueError('wrong Full DINO N2 public inventories')
    scores = {(x['query_role'], x['reference_panel']): x for x in score_inventory['entries']}
    witnesses = {(x['query_role'], x['reference_panel']): x for x in witness_inventory['entries']}
    expected = {(q, p) for q in ROLES for p in PANELS}
    if set(scores) != expected or set(witnesses) != expected:
        raise ValueError('public inventories do not cover the exact six registered cells')

    coordinate_output = OUT / 'coordinate-review.json'
    coordinate_inputs = OUT / 'coordinate-review.inputs.json'
    bundle_output = OUT / 'bundle-review.json'
    bundle_inputs = OUT / 'bundle-review.inputs.json'
    execution_inventory = OUT / 'execution-inventory.json'
    execution_request = OUT / 'execution-request.json'
    coordinate_panels, arithmetic_panels, execution_entries = [], [], []
    implementation_hashes = set()

    for role in ROLES:
        for panel in PANELS:
            key = (role, panel)
            score_entry, witness_entry = scores[key], witnesses[key]
            score_id, witness_id = score_entry['id'], witness_entry['id']
            score_spec = Path(score_entry['spec_path']).resolve()
            witness_spec = Path(witness_entry['spec_path']).resolve()
            summary = Path(score_entry['output']).resolve()
            witness_output = Path(witness_entry['output']).resolve()
            score_receipt = ROOT / 'jobs' / score_id / 'receipt.json'
            witness_receipt = ROOT / 'jobs' / witness_id / 'receipt.json'
            required = (score_spec, witness_spec, summary, witness_output, score_receipt, witness_receipt)
            if not all(p.is_file() for p in required):
                raise FileNotFoundError(f'incomplete score/witness cell {key}')
            if sha(score_spec) != score_entry['spec_sha256'] or sha(witness_spec) != witness_entry['spec_sha256']:
                raise ValueError(f'spec digest mismatch {key}')
            ss, ws = json.loads(score_spec.read_text()), json.loads(witness_spec.read_text())
            sr, wr = json.loads(score_receipt.read_text()), json.loads(witness_receipt.read_text())
            if ss.get('id') != score_id or ws.get('id') != witness_id:
                raise ValueError(f'spec ID mismatch {key}')
            if (sr.get('id') != score_id or sr.get('status') != 'complete' or sr.get('returncode') != 0
                    or str(summary) not in sr.get('expected_outputs', [])):
                raise ValueError(f'score receipt is not successful/bound {key}')
            if (wr.get('id') != witness_id or wr.get('status') != 'complete' or wr.get('returncode') != 0
                    or str(witness_output) not in wr.get('expected_outputs', [])):
                raise ValueError(f'witness receipt is not successful/bound {key}')
            summary_doc, witness_doc = json.loads(summary.read_text()), json.loads(witness_output.read_text())
            if (witness_doc.get('status') != 'passed'
                    or witness_doc.get('comparison_identity') != summary_doc.get('comparison_identity')):
                raise ValueError(f'witness does not pass/match exact score summary {key}')
            impl = witness_doc.get('implementation', {}).get('sha256')
            if not impl:
                raise ValueError(f'witness implementation is missing {key}')
            implementation_hashes.add(impl)
            summary_binding, witness_binding = bind(summary), bind(witness_output)
            coordinate_panels.append({'summary': summary_binding, 'witness': witness_binding})
            arithmetic_panels.append({'summary': summary_binding, 'witness': witness_binding,
                                      'arithmetic_output': str(OUT / f'{role}__{panel}-arithmetic.json')})
            execution_entries.append({
                'query_role': role, 'reference_panel': panel,
                'score': {'id': score_id, 'spec_path': str(score_spec), 'spec_sha256': sha(score_spec),
                          'receipt_path': str(score_receipt), 'receipt_sha256': sha(score_receipt),
                          'summary_path': str(summary), 'summary_sha256': sha(summary)},
                'witness': {'id': witness_id, 'spec_path': str(witness_spec), 'spec_sha256': sha(witness_spec),
                            'receipt_path': str(witness_receipt), 'receipt_sha256': sha(witness_receipt),
                            'output_path': str(witness_output), 'output_sha256': sha(witness_output)}})
    if len(implementation_hashes) != 1:
        raise ValueError('scalar witness implementation changed across six cells')

    write_new(coordinate_inputs, {'output': str(coordinate_output), 'panels': coordinate_panels})
    write_new(bundle_inputs, {'campaign_root': str(ROOT), 'output': str(bundle_output),
                              'reviewed_witness_implementation_sha256': sorted(implementation_hashes),
                              'panels': arithmetic_panels})
    write_new(execution_inventory, {'schema': 'manager-score-execution-inventory-v1', 'status': 'complete',
                                    'dataset_id': 'monet-dino-full', 'training_rows': 2_000_000,
                                    'method': 'N2', 'entries': execution_entries})
    write_new(execution_request, {'packets': [{'inventory': str(execution_inventory),
        'reviews': {'N2': {'coordinate': str(coordinate_output), 'arithmetic': str(bundle_output)}}}]})
    write_new(OUT / 'staging-receipt.json', {'schema': 'full-dino-rowwise2m-N2-public-review-staging-v1',
        'status': 'complete_pending_reviews', 'score_inventory': bind(SCORES), 'witness_inventory': bind(WITNESSES),
        'coordinate_inputs': bind(coordinate_inputs), 'bundle_inputs': bind(bundle_inputs),
        'execution_inventory': bind(execution_inventory), 'execution_request': bind(execution_request),
        'cells': [{'query_role': q, 'reference_panel': p} for q in ROLES for p in PANELS]})
    print(json.dumps({'status': 'complete_pending_reviews', 'output_dir': str(OUT),
        'coordinate_inputs': bind(coordinate_inputs), 'bundle_inputs': bind(bundle_inputs),
        'execution_inventory': bind(execution_inventory), 'execution_request': bind(execution_request),
        'staging_receipt': bind(OUT / 'staging-receipt.json')}, sort_keys=True))


if __name__ == '__main__':
    main()
