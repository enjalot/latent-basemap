"""Stage unchanged score-bundle and execution-review inputs for Jina N2 2M sealed scores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

R = Path('/data2/latent-basemap-research/benchmark-20261019')
PUB = R / 'test-gates/jina-multilingual-rowwise2m-N2-score-publication-v1/publication.json'
PUB_CLOSURE = R / 'reports/jina-multilingual-2m-N2-sealed-score-publication-execution-closure-v1.json'
WITNESS_INV = R / 'reports/score-reviews/jina-multilingual-rowwise2m-N2-sealed-witness-inventory-v1.json'
OUT = R / 'reports/score-reviews/jina-multilingual-rowwise2m-N2-test-review-v1'
PANELS = {'ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m'}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bind(path: Path) -> dict:
    return {'path': str(path), 'sha256': sha(path)}


def flag(argv: list[str], name: str) -> str:
    i = argv.index(name)
    if i + 1 >= len(argv):
        raise ValueError(f'missing value after {name}')
    return argv[i + 1]


def put(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    publication = json.loads(PUB.read_text())
    closure = json.loads(PUB_CLOSURE.read_text())
    witness_inventory = json.loads(WITNESS_INV.read_text())
    if publication.get('status') != 'published' or publication.get('test_scores_computed') is not False:
        raise ValueError('published test score gate is not the expected authorized publication')
    if closure.get('status') != 'passed' or closure.get('failures'):
        raise ValueError('published score execution closure is not passed')
    if witness_inventory.get('status') != 'staged_pending_root_review':
        raise ValueError('sealed witness inventory has unexpected status')
    witness_by_panel = {x['reference_panel']: x for x in witness_inventory['jobs']}
    if set(witness_by_panel) != PANELS:
        raise ValueError('witness inventory does not contain exactly the three registered panels')
    panels = []
    executions = []
    seen = set()
    for published in publication['jobs']:
        score_spec_path = Path(published['path'])
        if sha(score_spec_path) != published['sha256']:
            raise ValueError(f'published score spec changed: {score_spec_path}')
        score_spec = json.loads(score_spec_path.read_text())
        config = json.loads(flag(score_spec['argv'], '--config'))
        identity = (config.get('dataset_id'), config.get('method'), config.get('training_rows'), config.get('query_role'))
        if identity != ('jina-multilingual', 'N2', 2_000_000, 'test_queries'):
            raise ValueError(f'unexpected score identity: {identity}')
        panel = config['reference_panel']
        if panel not in PANELS or panel in seen:
            raise ValueError(f'unexpected or duplicate panel: {panel}')
        seen.add(panel)
        witness = witness_by_panel[panel]
        summary = Path(score_spec['expected_outputs'][0])
        witness_spec_path = Path(witness['witness_spec']['path'])
        witness_spec = json.loads(witness_spec_path.read_text())
        score_id = score_spec['id']
        witness_id = witness_spec['id']
        score_receipt_path = R / 'jobs' / score_id / 'receipt.json'
        witness_receipt_path = R / 'jobs' / witness_id / 'receipt.json'
        if not summary.is_file() or not Path(witness['witness_output']).is_file():
            raise FileNotFoundError(f'panel summary or witness missing: {panel}')
        score_receipt = json.loads(score_receipt_path.read_text())
        witness_receipt = json.loads(witness_receipt_path.read_text())
        for name, receipt, expected_id, expected_output, spec in (
            ('score', score_receipt, score_id, summary, score_spec),
            ('witness', witness_receipt, witness_id, Path(witness['witness_output']), witness_spec),
        ):
            if (receipt.get('id') != expected_id or receipt.get('status') != 'complete'
                    or receipt.get('returncode') != 0 or receipt.get('spec_sha256') != hashlib.sha256(
                        json.dumps(spec, sort_keys=True).encode()).hexdigest()
                    or str(expected_output) not in receipt.get('expected_outputs', [])):
                raise ValueError(f'{name} receipt does not exactly bind successful output: {panel}')
        arithmetic = OUT / f'{panel}-arithmetic.json'
        panels.append({'summary': bind(summary), 'witness': bind(Path(witness['witness_output'])),
                       'arithmetic_output': str(arithmetic)})
        executions.append({
            'query_role': 'test_queries', 'reference_panel': panel,
            'score': {'id': score_id, 'receipt_path': str(score_receipt_path),
                      'receipt_sha256': sha(score_receipt_path), 'spec_path': str(score_spec_path),
                      'spec_sha256': sha(score_spec_path), 'summary_path': str(summary), 'summary_sha256': sha(summary)},
            'witness': {'id': witness_id, 'output_path': witness['witness_output'],
                        'output_sha256': sha(Path(witness['witness_output'])),
                        'receipt_path': str(witness_receipt_path), 'receipt_sha256': sha(witness_receipt_path),
                        'spec_path': str(witness_spec_path), 'spec_sha256': sha(witness_spec_path)},
        })
    if seen != PANELS or len(panels) != 3:
        raise ValueError('expected exactly three successful sealed panels')
    bundle_input = OUT / 'bundle-review.inputs.json'
    bundle_output = OUT / 'bundle-review.json'
    inventory = OUT / 'test-execution-inventory.json'
    request = OUT / 'test-execution-request.json'
    put(bundle_input, {'campaign_root': str(R), 'output': str(bundle_output),
                       'reviewed_witness_implementation_sha256': ['61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c'],
                       'panels': panels})
    put(inventory, {'schema': 'benchmark-score-execution-inventory-v1', 'status': 'complete',
                    'dataset_id': 'jina-multilingual', 'entries': executions})
    put(request, {'packets': [{'inventory': str(inventory), 'score_publication': str(PUB),
                              'reviews': {'N2': {'arithmetic': str(bundle_output)}}}]})
    print(json.dumps({'bundle_input': bind(bundle_input), 'inventory': bind(inventory),
                      'request': bind(request), 'panels': len(panels)}, indent=2))


if __name__ == '__main__':
    main()
