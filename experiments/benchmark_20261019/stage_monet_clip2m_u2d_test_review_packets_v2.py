"""Stage exact bundle and execution-review inputs for CLIP 2M U2-d test scores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
OUT = ROOT / 'reports/score-reviews/monet-clip-rowwise2m-U2-d-test-review-packets-v2'
PUBLICATION = ROOT / 'test-gates/monet-clip-rowwise2m-U2-d-score-publication-continuation-v1/publication.json'
WITNESS_INVENTORY = ROOT / 'reports/score-reviews/monet-clip-rowwise2m-U2-d-sealed-witnesses-v2/inventory.json'
WITNESS_SHA = '61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c'
PANELS = ('ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bind(path: Path) -> dict:
    path = path.resolve()
    return {'path': str(path), 'sha256': sha(path)}


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    publication = json.loads(PUBLICATION.read_text())
    witness_inventory = json.loads(WITNESS_INVENTORY.read_text())
    if publication.get('status') != 'published' or publication.get('test_scores_computed') is not False:
        raise ValueError('CLIP sealed score publication state is not the expected published gate')
    if (witness_inventory.get('dataset_id'), witness_inventory.get('training_rows'), witness_inventory.get('method')) != (
            'monet-clip', 2_000_000, 'U2-d'):
        raise ValueError('CLIP witness inventory identity mismatch')
    implementation = witness_inventory.get('witness_implementation', {})
    if implementation.get('sha256') != WITNESS_SHA or sha(Path(implementation['path'])) != WITNESS_SHA:
        raise ValueError('witness implementation mismatch')
    w_by_panel = {e['reference_panel']: e for e in witness_inventory['entries']}
    if set(w_by_panel) != set(PANELS):
        raise ValueError('witness panel set mismatch')

    score_by_panel = {}
    for job in publication['jobs']:
        spec_path = Path(job['path']).resolve()
        spec = json.loads(spec_path.read_text())
        if sha(spec_path) != job['sha256']:
            raise ValueError('published score specification hash mismatch')
        argv = spec['argv']
        cfg = json.loads(argv[argv.index('--config') + 1])
        panel = cfg['reference_panel']
        if panel in score_by_panel:
            raise ValueError(f'duplicate published score panel: {panel}')
        score_by_panel[panel] = (spec_path, spec, Path(argv[argv.index('--out') + 1]).resolve() / 'summary.json')
    if set(score_by_panel) != set(PANELS):
        raise ValueError('score publication panel set mismatch')

    bundle_out, bundle_in = OUT / 'bundle-review.json', OUT / 'bundle-review.inputs.json'
    exec_inventory, exec_request = OUT / 'execution-inventory.json', OUT / 'execution-request.json'
    bundle_panels, executions = [], []
    for panel in PANELS:
        score_spec_path, score_spec, summary = score_by_panel[panel]
        witness_entry = w_by_panel[panel]
        score_id, witness_id = score_spec['id'], witness_entry['id']
        witness_spec_path = Path(witness_entry['spec_path']).resolve()
        witness_output = Path(witness_entry['output']).resolve()
        score_receipt = ROOT / 'jobs' / score_id / 'receipt.json'
        witness_receipt = ROOT / 'jobs' / witness_id / 'receipt.json'
        required = (score_spec_path, witness_spec_path, summary, witness_output, score_receipt, witness_receipt)
        if not all(p.is_file() for p in required):
            raise FileNotFoundError(f'incomplete score/witness artifacts for {panel}')
        sr, wr = json.loads(score_receipt.read_text()), json.loads(witness_receipt.read_text())
        if sr.get('status') != 'complete' or sr.get('returncode') != 0 or sr.get('id') != score_id:
            raise ValueError(f'score receipt is not successful for {panel}')
        if wr.get('status') != 'complete' or wr.get('returncode') != 0 or wr.get('id') != witness_id:
            raise ValueError(f'witness receipt is not successful for {panel}')
        if str(summary) not in sr.get('expected_outputs', []) or str(witness_output) not in wr.get('expected_outputs', []):
            raise ValueError(f'score/witness output binding mismatch for {panel}')
        witness = json.loads(witness_output.read_text())
        summary_doc = json.loads(summary.read_text())
        if witness.get('status') != 'passed' or witness.get('implementation', {}).get('sha256') != WITNESS_SHA:
            raise ValueError(f'witness is not passing the registered implementation for {panel}')
        if witness.get('comparison_identity') != summary_doc.get('comparison_identity'):
            raise ValueError(f'witness identity differs from score for {panel}')
        summary_binding, witness_binding = bind(summary), bind(witness_output)
        bundle_panels.append({'summary': summary_binding, 'witness': witness_binding,
                              'arithmetic_output': str(OUT / f'{panel}-arithmetic.json')})
        executions.append({
            'query_role': 'test_queries', 'reference_panel': panel,
            'score': {'id': score_id, 'spec_path': str(score_spec_path), 'spec_sha256': sha(score_spec_path),
                      'receipt_path': str(score_receipt), 'receipt_sha256': sha(score_receipt),
                      'summary_path': str(summary), 'summary_sha256': sha(summary)},
            'witness': {'id': witness_id, 'spec_path': str(witness_spec_path), 'spec_sha256': sha(witness_spec_path),
                        'receipt_path': str(witness_receipt), 'receipt_sha256': sha(witness_receipt),
                        'output_path': str(witness_output), 'output_sha256': sha(witness_output)}})
    write(bundle_in, {'campaign_root': str(ROOT), 'output': str(bundle_out),
                      'reviewed_witness_implementation_sha256': [WITNESS_SHA], 'panels': bundle_panels})
    write(exec_inventory, {'schema': 'manager-score-execution-inventory-v1', 'status': 'complete',
                           'dataset_id': 'monet-clip', 'training_rows': 2_000_000, 'method': 'U2-d',
                           'score_publication': bind(PUBLICATION), 'witness_inventory': bind(WITNESS_INVENTORY),
                           'entries': executions})
    write(exec_request, {'packets': [{'inventory': str(exec_inventory), 'score_publication': str(PUBLICATION),
                                      'reviews': {'U2-d': {'arithmetic': str(bundle_out)}}}]})
    index = OUT / 'staging-receipt.json'
    write(index, {'schema': 'monet-clip-rowwise2m-U2-d-sealed-review-packet-v1',
                  'status': 'complete_pending_review', 'publication': bind(PUBLICATION),
                  'witness_inventory': bind(WITNESS_INVENTORY), 'bundle_inputs': bind(bundle_in),
                  'execution_inventory': bind(exec_inventory), 'execution_request': bind(exec_request),
                  'panels': list(PANELS)})
    print(json.dumps({'receipt': bind(index), 'outputs': [str(p) for p in (bundle_in, exec_inventory, exec_request)]}, indent=2))


if __name__ == '__main__':
    main()
