"""Stage exact coordinate, arithmetic and execution inputs for Full DINO 2M U2-d test."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
OUT = ROOT / 'reports/score-reviews/monet-dino-full-rowwise2m-U2-d-test-review-packets-v1'
PUBLICATION = ROOT / 'test-gates/monet-dino-full-rowwise2m-U2-d-score-publication-v1/publication.json'
WITNESS_INVENTORY = ROOT / 'reports/score-reviews/monet-dino-full-rowwise2m-U2-d-sealed-witnesses-v1/inventory.json'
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
    if publication.get('status') != 'published' or witness_inventory.get('method') != 'U2-d':
        raise ValueError('publication or witness method binding is not qualified')
    if witness_inventory.get('training_rows') != 2_000_000:
        raise ValueError('witness inventory is not for the registered 2M fit')
    if witness_inventory.get('witness_implementation', {}).get('sha256') != WITNESS_SHA:
        raise ValueError('witness implementation mismatch')
    if sha(Path(witness_inventory['witness_implementation']['path'])) != WITNESS_SHA:
        raise ValueError('current witness implementation bytes mismatch')
    w_by_panel = {e['reference_panel']: e for e in witness_inventory['entries']}
    if set(w_by_panel) != set(PANELS):
        raise ValueError('witness panel set mismatch')
    score_by_panel = {}
    for job in publication['jobs']:
        spec = json.loads(Path(job['path']).read_text())
        argv = spec['argv']
        cfg = json.loads(argv[argv.index('--config') + 1])
        panel = cfg['reference_panel']
        if panel in score_by_panel:
            raise ValueError(f'duplicate published score panel: {panel}')
        score_by_panel[panel] = (Path(job['path']), job, spec, cfg, Path(argv[argv.index('--out') + 1]) / 'summary.json')
    if set(score_by_panel) != set(PANELS):
        raise ValueError('score publication panel set mismatch')

    OUT.mkdir(parents=True)
    coord_out = OUT / 'coordinate-review.json'
    coord_in = OUT / 'coordinate-review.inputs.json'
    bundle_out = OUT / 'bundle-review.json'
    bundle_in = OUT / 'bundle-review.inputs.json'
    exec_inventory = OUT / 'execution-inventory.json'
    exec_request = OUT / 'execution-request.json'
    coord_panels, bundle_panels, executions = [], [], []
    for panel in PANELS:
        _, jobref, score_spec, cfg, summary = score_by_panel[panel]
        w = w_by_panel[panel]
        score_id, witness_id = score_spec['id'], w['id']
        score_spec_path = Path(jobref['path']).resolve()
        witness_spec_path = Path(w['spec_path']).resolve()
        witness_output = Path(w['output']).resolve()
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
        if str(summary.resolve()) not in sr.get('expected_outputs', []) or str(witness_output) not in wr.get('expected_outputs', []):
            raise ValueError(f'score/witness output binding mismatch for {panel}')
        witness = json.loads(witness_output.read_text())
        if witness.get('status') != 'passed' or witness.get('implementation', {}).get('sha256') != WITNESS_SHA:
            raise ValueError(f'witness is not passing the registered implementation for {panel}')
        if witness.get('comparison_identity') != json.loads(summary.read_text()).get('comparison_identity'):
            raise ValueError(f'witness identity does not match score for {panel}')
        summary_binding, witness_binding = bind(summary), bind(witness_output)
        coord_panels.append({'summary': summary_binding, 'witness': witness_binding})
        bundle_panels.append({'summary': summary_binding, 'witness': witness_binding,
                              'arithmetic_output': str(OUT / f'{panel}-arithmetic.json')})
        executions.append({
            'query_role': 'test_queries', 'reference_panel': panel,
            'score': {'id': score_id, 'spec_path': str(score_spec_path), 'spec_sha256': sha(score_spec_path),
                      'receipt_path': str(score_receipt), 'receipt_sha256': sha(score_receipt),
                      'summary_path': str(summary.resolve()), 'summary_sha256': sha(summary)},
            'witness': {'id': witness_id, 'spec_path': str(witness_spec_path), 'spec_sha256': sha(witness_spec_path),
                        'receipt_path': str(witness_receipt), 'receipt_sha256': sha(witness_receipt),
                        'output_path': str(witness_output), 'output_sha256': sha(witness_output)},
        })
    write(coord_in, {'output': str(coord_out), 'panels': coord_panels})
    write(bundle_in, {'campaign_root': str(ROOT), 'output': str(bundle_out),
                      'reviewed_witness_implementation_sha256': [WITNESS_SHA], 'panels': bundle_panels})
    write(exec_inventory, {'schema': 'manager-score-execution-inventory-v1', 'status': 'complete',
                           'dataset_id': 'monet-dino-full', 'training_rows': 2_000_000, 'method': 'U2-d',
                           'score_publication': bind(PUBLICATION), 'witness_inventory': bind(WITNESS_INVENTORY),
                           'entries': executions})
    write(exec_request, {'packets': [{'inventory': str(exec_inventory), 'score_publication': str(PUBLICATION),
                                      'reviews': {'U2-d': {'coordinate': str(coord_out), 'arithmetic': str(bundle_out)}}}]})
    index = OUT / 'staging-receipt.json'
    write(index, {'schema': 'full-dino-rowwise2m-U2-d-sealed-review-packet-v1', 'status': 'complete_pending_review',
                  'publication': bind(PUBLICATION), 'witness_inventory': bind(WITNESS_INVENTORY),
                  'coordinate_inputs': bind(coord_in), 'bundle_inputs': bind(bundle_in),
                  'execution_inventory': bind(exec_inventory), 'execution_request': bind(exec_request),
                  'panels': list(PANELS)})
    print(json.dumps({'receipt': bind(index), 'outputs': [str(p) for p in (coord_in, bundle_in, exec_inventory, exec_request)]}, indent=2))


if __name__ == '__main__':
    main()
