"""Stage the completed FineWeb 2M N2 sealed score review packet.

This metadata-only builder binds the published score triplet, successful
scheduler receipts, exact summaries, and exhaustive scalar witnesses. It does
not compute or alter benchmark scores.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
INVENTORY = ROOT / 'reports/score-reviews/larger-sealed-scalar-witness-job-inventory-v8-fineweb-n2-union.json'
OUT = ROOT / 'reports/score-reviews/fineweb2m-N2-sealed-review-v1'
METHOD = 'N2'
PANELS = ('ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bind(path: Path) -> dict:
    return {'path': str(path), 'sha256': sha(path)}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    inv = json.loads(INVENTORY.read_text())
    selected = [x for x in inv['jobs'] if x.get('dataset_id') == 'jina-fineweb-en'
                and int(x.get('training_rows', -1)) == 2_000_000
                and x.get('method') == METHOD and x.get('query_role') == 'test_queries']
    if {x['reference_panel'] for x in selected} != set(PANELS) or len(selected) != 3:
        raise ValueError('inventory does not contain exactly the registered FineWeb N2 test panels')
    out_paths = [OUT / f'{METHOD}-test-bundle-review.inputs.json',
                 OUT / f'{METHOD}-test-execution-inventory.json',
                 OUT / f'{METHOD}-test-execution-request.json',
                 OUT / 'staging-receipt.json']
    if any(p.exists() for p in out_paths):
        raise FileExistsError('one or more declared outputs already exist')
    bundle_panels, execution_entries = [], []
    publications = set()
    for item in sorted(selected, key=lambda x: PANELS.index(x['reference_panel'])):
        score_spec_path = Path(item['score_spec']['path'])
        witness_spec_path = Path(item['witness_spec']['path'])
        summary_path = Path(item['score_summary']['path'])
        witness_output = Path(item['witness_output'])
        score_receipt_path = ROOT / 'jobs' / item['score_spec']['id'] / 'receipt.json'
        witness_receipt_path = ROOT / 'jobs' / item['witness_spec']['id'] / 'receipt.json'
        for path in (score_spec_path, witness_spec_path, summary_path, witness_output,
                     score_receipt_path, witness_receipt_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        score_spec, witness_spec = json.loads(score_spec_path.read_text()), json.loads(witness_spec_path.read_text())
        score_receipt, witness_receipt = json.loads(score_receipt_path.read_text()), json.loads(witness_receipt_path.read_text())
        if (score_spec.get('id') != item['score_spec']['id']
                or sha(score_spec_path) != item['score_spec']['sha256']
                or score_receipt.get('id') != score_spec['id']
                or score_receipt.get('status') != 'complete'
                or score_receipt.get('returncode') != 0):
            raise ValueError(f"score receipt/spec binding failed for {item['reference_panel']}")
        if (str(summary_path) not in score_spec.get('expected_outputs', [])
                or str(summary_path) not in score_receipt.get('expected_outputs', [])):
            raise ValueError(f"summary is not the exact completed score output for {item['reference_panel']}")
        if item['score_summary'].get('sha256') != sha(summary_path):
            raise ValueError(f"summary SHA differs from refreshed dependency inventory for {item['reference_panel']}")
        if (witness_spec.get('id') != item['witness_spec']['id']
                or sha(witness_spec_path) != item['witness_spec']['sha256']
                or witness_receipt.get('id') != witness_spec['id']
                or witness_receipt.get('status') != 'complete'
                or witness_receipt.get('returncode') != 0
                or str(witness_output) not in witness_receipt.get('expected_outputs', [])):
            raise ValueError(f"witness receipt/spec binding failed for {item['reference_panel']}")
        pubs = item['score_publication']
        publication_path = Path(pubs['path'])
        if sha(publication_path) != pubs['sha256']:
            raise ValueError('score publication binding changed')
        publications.add(str(publication_path))
        bundle_panels.append({'summary': bind(summary_path), 'witness': bind(witness_output),
                              'arithmetic_output': str(OUT / f"{item['reference_panel']}-arithmetic.json")})
        execution_entries.append({
            'query_role': 'test_queries', 'reference_panel': item['reference_panel'],
            'score': {'id': score_spec['id'], 'spec_path': str(score_spec_path),
                      'spec_sha256': sha(score_spec_path), 'receipt_path': str(score_receipt_path),
                      'receipt_sha256': sha(score_receipt_path), 'summary_path': str(summary_path),
                      'summary_sha256': sha(summary_path)},
            'witness': {'id': witness_spec['id'], 'spec_path': str(witness_spec_path),
                        'spec_sha256': sha(witness_spec_path), 'receipt_path': str(witness_receipt_path),
                        'receipt_sha256': sha(witness_receipt_path), 'output_path': str(witness_output),
                        'output_sha256': sha(witness_output)},
        })
    if len(publications) != 1:
        raise ValueError('score panels do not share one published gate')
    OUT.mkdir(parents=True)
    bundle_path, inventory_path, request_path, receipt_path = out_paths
    bundle = {'campaign_root': str(ROOT), 'output': str(OUT / f'{METHOD}-test-bundle-review.json'),
              'reviewed_witness_implementation_sha256': inv['witness_implementation']['sha256'],
              'panels': bundle_panels}
    execution_inventory = {'schema': 'benchmark-larger-sealed-method-execution-inventory-v1',
                           'status': 'complete', 'entries': execution_entries}
    request = {'packets': [{'inventory': str(inventory_path),
                            'score_publication': next(iter(publications)),
                            'reviews': {METHOD: {'arithmetic': bundle['output']}}}]}
    for path, obj in ((bundle_path, bundle), (inventory_path, execution_inventory), (request_path, request)):
        with path.open('x') as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.write('\n')
    receipt = {'schema': 'fineweb2m-N2-sealed-review-packet-v1', 'status': 'complete_pending_manager_review',
               'source_inventory': bind(INVENTORY), 'panels': [x['reference_panel'] for x in execution_entries],
               'bundle_inputs': bind(bundle_path), 'execution_inventory': bind(inventory_path),
               'execution_request': bind(request_path), 'score_publication': next(iter(publications))}
    with receipt_path.open('x') as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
        f.write('\n')
    print(json.dumps({'status': 'complete_pending_manager_review',
                      'outputs': [{'path': str(p), 'sha256': sha(p)} for p in out_paths]}, sort_keys=True))


if __name__ == '__main__':
    main()
