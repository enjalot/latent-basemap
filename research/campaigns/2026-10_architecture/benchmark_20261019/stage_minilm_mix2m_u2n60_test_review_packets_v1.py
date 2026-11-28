"""Stage MiniMix 2M U2-n60 sealed review packets from exact successful scores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
PUBLICATION = ROOT / 'test-gates/minilm-mix-rowwise2m-U2-n60-score-publication-continuation-v1/publication.json'
WITNESS_INVENTORY = ROOT / 'reports/score-reviews/minilm-mix-rowwise2m-U2-n60-sealed-witnesses-v4/inventory.json'
OUT = ROOT / 'reports/score-reviews/minilm-mix-rowwise2m-U2-n60-test-review-packets-v1'
WITNESS_SHA = '61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c'
PANELS = ('ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bind(path: Path) -> dict:
    return {'path': str(path), 'sha256': sha(path)}


def put(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    publication = json.loads(PUBLICATION.read_text())
    inv = json.loads(WITNESS_INVENTORY.read_text())
    if publication.get('status') != 'published' or publication.get('test_scores_computed') is not False:
        raise ValueError('Expected the sealed score publication gate')
    if (inv.get('schema') != 'minilm-mix-rowwise2m-U2-n60-sealed-scalar-witness-inventory-v4' or
            inv.get('status') != 'staged-and-guarded' or inv.get('dataset_id') != 'minilm-mix' or
            inv.get('method') != 'U2-n60' or inv.get('training_rows') != 2_000_000):
        raise ValueError('Unexpected Mini sealed witness inventory identity')
    if inv.get('publication') != bind(PUBLICATION):
        raise ValueError('Witness inventory publication binding changed')
    if inv.get('witness_implementation') != {'path': str(ROOT.parent.parent / 'repo-unused'), 'sha256': WITNESS_SHA}:
        # Validate the implementation separately; inventory path is absolute to the checkout.
        impl = Path(inv.get('witness_implementation', {}).get('path', ''))
        if inv.get('witness_implementation', {}).get('sha256') != WITNESS_SHA or sha(impl) != WITNESS_SHA:
            raise ValueError('Frozen witness implementation binding changed')
    w_by_panel = {entry['reference_panel']: entry for entry in inv.get('entries', [])}
    if len(w_by_panel) != 3 or set(w_by_panel) != set(PANELS):
        raise ValueError('Witness inventory must contain exactly three registered panels')

    score_by_panel = {}
    for item in publication.get('jobs', []):
        score_spec_path = Path(item['path'])
        if sha(score_spec_path) != item['sha256']:
            raise ValueError(f'Published score spec changed: {score_spec_path}')
        spec = json.loads(score_spec_path.read_text())
        argv = spec['argv']
        cfg = json.loads(argv[argv.index('--config') + 1])
        panel = cfg.get('reference_panel')
        if panel in score_by_panel:
            raise ValueError(f'Duplicate published panel {panel}')
        score_by_panel[panel] = (score_spec_path, spec, Path(spec['expected_outputs'][0]))
    if set(score_by_panel) != set(PANELS):
        raise ValueError('Published score gate is not the exact three-panel set')

    OUT.mkdir(parents=True)
    bundle_out, bundle_in = OUT / 'bundle-review.json', OUT / 'bundle-review.inputs.json'
    exec_inventory, exec_request = OUT / 'execution-inventory.json', OUT / 'execution-request.json'
    bundle_panels, executions = [], []
    for panel in PANELS:
        entry = w_by_panel[panel]
        score_spec_path, score_spec, summary = score_by_panel[panel]
        score_id = score_spec['id']
        witness_spec_path = Path(entry['witness_spec']['path'])
        witness_output = Path(entry['witness_output'])
        witness_id = entry['witness_spec']['id']
        score_receipt = Path(entry['score_receipt']['path'])
        witness_receipt = ROOT / 'jobs' / witness_id / 'receipt.json'
        score_summary = Path(entry['score_summary']['path'])
        required = (score_spec_path, summary, score_receipt, witness_spec_path, witness_output, witness_receipt)
        if not all(p.is_file() for p in required):
            raise FileNotFoundError(f'Incomplete score/witness panel {panel}: {required}')
        if score_summary != summary or sha(summary) != entry['score_summary']['sha256']:
            raise ValueError(f'Score summary path/hash mismatch for {panel}')
        sr = json.loads(score_receipt.read_text())
        wr = json.loads(witness_receipt.read_text())
        ws = json.loads(witness_spec_path.read_text())
        if (sr.get('id') != score_id or sr.get('status') != 'complete' or sr.get('returncode') != 0 or
                sr.get('spec_sha256') != hashlib.sha256(json.dumps(score_spec, sort_keys=True).encode()).hexdigest() or
                str(summary) not in sr.get('expected_outputs', [])):
            raise ValueError(f'Score scheduler receipt does not bind successful score {panel}')
        if sha(score_receipt) != entry['score_receipt']['sha256']:
            raise ValueError(f'Score receipt changed after inventory for {panel}')
        if (ws.get('id') != witness_id or sha(witness_spec_path) != entry['witness_spec']['sha256'] or
                ws.get('expected_outputs') != [str(witness_output)]):
            raise ValueError(f'Witness spec mismatch for {panel}')
        if (wr.get('id') != witness_id or wr.get('status') != 'complete' or wr.get('returncode') != 0 or
                wr.get('spec_sha256') != hashlib.sha256(json.dumps(ws, sort_keys=True).encode()).hexdigest() or
                str(witness_output) not in wr.get('expected_outputs', [])):
            raise ValueError(f'Witness scheduler receipt does not bind successful witness {panel}')
        witness = json.loads(witness_output.read_text())
        score_doc = json.loads(summary.read_text())
        if witness.get('status') != 'passed' or witness.get('implementation', {}).get('sha256') != WITNESS_SHA:
            raise ValueError(f'Witness failed or used an unexpected implementation for {panel}')
        if witness.get('comparison_identity') != score_doc.get('comparison_identity'):
            raise ValueError(f'Witness and score identities differ for {panel}')
        bundle_panels.append({'summary': bind(summary), 'witness': bind(witness_output),
                              'arithmetic_output': str(OUT / f'{panel}-arithmetic.json')})
        executions.append({
            'query_role': 'test_queries', 'reference_panel': panel,
            'score': {'id': score_id, 'spec_path': str(score_spec_path), 'spec_sha256': sha(score_spec_path),
                      'receipt_path': str(score_receipt), 'receipt_sha256': sha(score_receipt),
                      'summary_path': str(summary), 'summary_sha256': sha(summary)},
            'witness': {'id': witness_id, 'spec_path': str(witness_spec_path), 'spec_sha256': sha(witness_spec_path),
                        'receipt_path': str(witness_receipt), 'receipt_sha256': sha(witness_receipt),
                        'output_path': str(witness_output), 'output_sha256': sha(witness_output)},
        })
    put(bundle_in, {'campaign_root': str(ROOT), 'output': str(bundle_out),
                    'reviewed_witness_implementation_sha256': [WITNESS_SHA], 'panels': bundle_panels})
    put(exec_inventory, {'schema': 'manager-score-execution-inventory-v1', 'status': 'complete',
                         'dataset_id': 'minilm-mix', 'training_rows': 2_000_000, 'method': 'U2-n60',
                         'score_publication': bind(PUBLICATION), 'witness_inventory': bind(WITNESS_INVENTORY),
                         'entries': executions})
    put(exec_request, {'packets': [{'inventory': str(exec_inventory), 'score_publication': str(PUBLICATION),
                                    'reviews': {'U2-n60': {'arithmetic': str(bundle_out)}}}]})
    put(OUT / 'staging-receipt.json', {'schema': 'minilm-mix-rowwise2m-U2-n60-test-review-packet-v1',
                                      'status': 'complete_pending_review', 'publication': bind(PUBLICATION),
                                      'witness_inventory': bind(WITNESS_INVENTORY), 'panels': list(PANELS),
                                      'bundle_inputs': bind(bundle_in), 'execution_inventory': bind(exec_inventory),
                                      'execution_request': bind(exec_request)})
    print(json.dumps({'status': 'staged', 'panels': len(executions),
                      'bundle_inputs': bind(bundle_in), 'execution_inventory': bind(exec_inventory),
                      'execution_request': bind(exec_request)}, indent=2))


if __name__ == '__main__':
    main()
