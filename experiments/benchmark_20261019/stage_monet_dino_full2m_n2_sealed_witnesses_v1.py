"""Stage Full-DINO retry44g N2 sealed scalar witnesses from published scores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path('/home/enjalot/code/latent-basemap')
PUBLICATION = ROOT / 'test-gates/monet-dino-full-rowwise2m-N2-retry44g-score-publication-v1/publication.json'
PUBLICATION_CLOSURE = ROOT / 'reports/monet-dino-full-2m-N2-sealed-score-publication-execution-closure-v1.json'
INFERENCE_CLOSURE = ROOT / 'reports/monet-dino-full-2m-N2-sealed-inference-execution-closure-v1.json'
WITNESS = REPO / 'experiments/benchmark_20261019/exact_map_rank_witness.py'
EXPECTED_WITNESS_SHA = '61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c'
OUT = ROOT / 'jobs/specs/monet-dino-full-rowwise2m-N2-retry44g-sealed-witnesses-v1'
INVENTORY = ROOT / 'reports/score-reviews/monet-dino-full-rowwise2m-N2-retry44g-sealed-witness-inventory-v1.json'
OUTPUT_ROOT = ROOT / 'reports/score-reviews/monet-dino-full-rowwise2m-N2-retry44g-sealed-witnesses-v1'
PANELS = {'ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m'}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bind(path: Path) -> dict[str, str]:
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path)}


def flag(argv: list[str], name: str) -> str:
    i = argv.index(name)
    if i + 1 >= len(argv):
        raise ValueError(f'missing value after {name}')
    return argv[i + 1]


def write_new(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main() -> None:
    if OUT.exists() or INVENTORY.exists() or OUTPUT_ROOT.exists():
        raise FileExistsError('sealed witness staging namespace already exists')
    publication = json.loads(PUBLICATION.read_text())
    publication_closure = json.loads(PUBLICATION_CLOSURE.read_text())
    inference_closure = json.loads(INFERENCE_CLOSURE.read_text())
    gate_binding = publication['gate']
    gate_path = Path(gate_binding['path'])
    gate = json.loads(gate_path.read_text())
    if publication.get('status') != 'published' or publication.get('test_scores_computed') is not False:
        raise ValueError('sealed score publication is not in published/score-ready state')
    if gate.get('status') != 'authorized' or sha(gate_path) != gate_binding['sha256']:
        raise ValueError('published score gate is missing, unauthorized, or changed')
    if publication_closure.get('status') != 'passed' or inference_closure.get('status') != 'passed':
        raise ValueError('root score/inference publication closure is not passed')
    if sha(WITNESS) != EXPECTED_WITNESS_SHA:
        raise ValueError('frozen scalar-witness implementation changed')
    grants = {g['context']['reference_panel']: g for g in gate.get('grants', [])}
    if set(grants) != PANELS or len(publication.get('jobs', [])) != 3:
        raise ValueError('gate/publication do not have the exact three registered panels')

    entries = []
    seen = set()
    for published in publication['jobs']:
        score_spec_path = Path(published['path']).resolve()
        if sha(score_spec_path) != published['sha256']:
            raise ValueError(f'published score spec changed: {score_spec_path}')
        score_spec = json.loads(score_spec_path.read_text())
        argv = score_spec['argv']
        config = json.loads(flag(argv, '--config'))
        identity = (config.get('dataset_id'), config.get('method'), config.get('training_rows'), config.get('query_role'))
        if identity != ('monet-dino-full', 'N2', 2_000_000, 'test_queries'):
            raise ValueError(f'unexpected score identity: {identity}')
        panel = config.get('reference_panel')
        if panel not in PANELS or panel in seen:
            raise ValueError(f'unexpected or duplicate test panel: {panel}')
        seen.add(panel)
        grant = grants[panel]
        if (grant.get('purpose') != 'score' or grant.get('dataset') != 'monet-dino-full'
                or grant['context'].get('method') != 'N2' or grant['context'].get('reference_panel') != panel
                or grant['context'].get('training_size') != (0 if panel == 'ref_heldout_1000000' else 2_000_000)):
            raise ValueError(f'gate context does not authorize exact panel {panel}')
        if len(score_spec.get('expected_outputs', [])) != 1:
            raise ValueError('published score must have exactly one summary output')
        summary = Path(score_spec['expected_outputs'][0]).resolve()
        score_id = score_spec['id']
        score_receipt = ROOT / 'jobs' / score_id / 'receipt.json'
        if not score_receipt.is_file() or not summary.is_file():
            raise FileNotFoundError(f'score dependency not yet complete: {score_id}')
        sr = json.loads(score_receipt.read_text())
        canonical = hashlib.sha256(json.dumps(score_spec, sort_keys=True).encode()).hexdigest()
        if (sr.get('id') != score_id or sr.get('status') != 'complete' or sr.get('returncode') != 0
                or sr.get('spec_sha256') != canonical or str(summary) not in sr.get('expected_outputs', [])):
            raise ValueError(f'score receipt mismatch for {score_id}')
        witness_id = score_id + '-scalar-witness-v1'
        output = OUTPUT_ROOT / f'{panel}.json'
        witness_spec = {'schema': 'benchmark-scheduled-job-v1', 'id': witness_id,
            'argv': [str(REPO / '.venv/bin/python'), '-m', 'experiments.benchmark_20261019.exact_map_rank_witness',
                '--summary', str(summary), '--query-map', flag(argv, '--query-map'),
                '--reference-map', flag(argv, '--reference-map'), '--query-ids', flag(argv, '--query-ids'),
                '--reference-ids', flag(argv, '--reference-ids'), '--truth-dir', flag(argv, '--truth-dir'),
                '--out', str(output)],
            'threads': 1, 'memory_gib': 2, 'seconds': 600, 'disk_gib': 0.25,
            'gpu': False, 'is_fit': False, 'expected_outputs': [str(output)]}
        witness_spec_path = OUT / f'{witness_id}.job.json'
        entries.append({'id': witness_id, 'spec_path': str(witness_spec_path), 'spec_body': witness_spec,
            'score_id': score_id, 'score_spec': bind(score_spec_path), 'score_receipt': bind(score_receipt),
            'summary': bind(summary), 'query_role': 'test_queries', 'reference_panel': panel,
            'output': str(output)})
    if seen != PANELS:
        raise ValueError(f'missing exact score panels: {sorted(PANELS - seen)}')

    for entry in entries:
        path = Path(entry['spec_path'])
        if Path(entry['output']).exists() or (ROOT / 'jobs' / entry['id'] / 'receipt.json').exists():
            raise FileExistsError(entry['id'])
        write_new(path, entry.pop('spec_body'))
        entry['spec_sha256'] = sha(path)
    write_new(INVENTORY, {'schema': 'monet-dino-full-rowwise2m-N2-sealed-scalar-witness-inventory-v1',
        'status': 'staged_pending_witness_execution', 'dataset_id': 'monet-dino-full', 'method': 'N2',
        'training_rows': 2_000_000, 'score_publication': bind(PUBLICATION),
        'score_publication_closure': bind(PUBLICATION_CLOSURE), 'inference_closure': bind(INFERENCE_CLOSURE),
        'witness_implementation': bind(WITNESS), 'entries': entries})
    print(json.dumps({'status': 'staged_pending_witness_execution', 'inventory': bind(INVENTORY),
                      'entries': len(entries)}, sort_keys=True))


if __name__ == '__main__':
    main()
