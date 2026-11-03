"""Stage exact scalar witnesses for the published Jina multilingual N2 2M test scores.

Metadata-only: binds the published gate/specs and successful scheduler receipts,
then creates fresh witness specs. It does not read score values.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path('/home/enjalot/code/latent-basemap')
PUBLICATION = ROOT / 'test-gates/jina-multilingual-rowwise2m-N2-score-publication-v1/publication.json'
CLOSURE = ROOT / 'reports/jina-multilingual-2m-N2-sealed-score-publication-execution-closure-v1.json'
OUT = ROOT / 'jobs/specs/jina-multilingual-rowwise2m-N2-sealed-witnesses-v1'
INVENTORY = ROOT / 'reports/score-reviews/jina-multilingual-rowwise2m-N2-sealed-witness-inventory-v1.json'
OUTPUT_ROOT = ROOT / 'reports/score-reviews/jina-multilingual-rowwise2m-N2-sealed-witnesses-v1'
WITNESS = REPO / 'experiments/benchmark_20261019/exact_map_rank_witness.py'
EXPECTED_WITNESS_SHA = '61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c'
PANELS = {'ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m'}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def flag(argv: list[str], name: str) -> str:
    index = argv.index(name)
    if index + 1 >= len(argv):
        raise ValueError(f'missing value for {name}')
    return argv[index + 1]


def write_new(path: Path, data: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def main() -> None:
    if OUT.exists() or INVENTORY.exists() or OUTPUT_ROOT.exists():
        raise FileExistsError('fresh sealed-witness outputs already exist')
    publication = json.loads(PUBLICATION.read_text())
    closure = json.loads(CLOSURE.read_text())
    gate_binding = publication['gate']
    gate_path = Path(gate_binding['path'])
    gate = json.loads(gate_path.read_text())
    if publication.get('status') != 'published' or publication.get('test_scores_computed') is not False:
        raise ValueError('score publication is not published with score computation authorized')
    if gate.get('status') != 'authorized' or len(gate.get('grants', [])) != 3:
        raise ValueError('test gate is not authorized for the three registered panels')
    if sha(gate_path) != gate_binding['sha256']:
        raise ValueError('published gate hash mismatch')
    if closure.get('status') not in {'passed', 'complete'}:
        raise ValueError('published score execution closure is not passed')
    if sha(WITNESS) != EXPECTED_WITNESS_SHA:
        raise ValueError('frozen scalar witness implementation changed')
    grants = {g['context']['reference_panel']: g for g in gate['grants']}
    if set(grants) != PANELS:
        raise ValueError('gate grant panels do not match exact registered set')

    jobs = []
    seen = set()
    for published_job in publication['jobs']:
        score_spec_path = Path(published_job['path'])
        if sha(score_spec_path) != published_job['sha256']:
            raise ValueError(f'published score spec changed: {score_spec_path}')
        score_spec = json.loads(score_spec_path.read_text())
        argv = score_spec['argv']
        config = json.loads(flag(argv, '--config'))
        identity = (config.get('dataset_id'), config.get('method'), config.get('training_rows'), config.get('query_role'))
        if identity != ('jina-multilingual', 'N2', 2_000_000, 'test_queries'):
            raise ValueError(f'unexpected score identity: {identity}')
        panel = config.get('reference_panel')
        if panel not in PANELS or panel in seen:
            raise ValueError(f'unexpected/duplicate reference panel: {panel}')
        seen.add(panel)
        grant = grants[panel]
        if grant['context'].get('method') != 'N2' or grant['context'].get('reference_panel') != panel:
            raise ValueError(f'gate context does not authorize {panel}')
        if panel != 'ref_heldout_1000000' and grant['context'].get('training_size') != 2_000_000:
            raise ValueError(f'gate training size mismatch for {panel}')
        if panel == 'ref_heldout_1000000' and grant['context'].get('training_size') != 0:
            raise ValueError('held-out grant training size mismatch')
        if len(score_spec.get('expected_outputs', [])) != 1 or not score_spec['expected_outputs'][0].endswith('/summary.json'):
            raise ValueError('score spec must have one summary output')
        summary = Path(score_spec['expected_outputs'][0])
        score_id = score_spec['id']
        score_receipt_path = ROOT / 'jobs' / score_id / 'receipt.json'
        if not score_receipt_path.is_file() or not summary.is_file():
            raise FileNotFoundError(f'successful score dependency is absent: {score_id}')
        score_receipt = json.loads(score_receipt_path.read_text())
        if (score_receipt.get('id') != score_id or score_receipt.get('status') != 'complete'
                or score_receipt.get('returncode') != 0
                or score_receipt.get('spec_sha256') != canonical_sha(score_spec)
                or str(summary) not in score_receipt.get('expected_outputs', [])):
            raise ValueError(f'score scheduler receipt mismatch: {score_id}')

        witness_id = score_id + '-scalar-witness-v1'
        output = OUTPUT_ROOT / f'{panel}.json'
        witness_spec = {
            'schema': 'benchmark-scheduled-job-v1', 'id': witness_id,
            'argv': [str(REPO / '.venv/bin/python'), '-m', 'experiments.benchmark_20261019.exact_map_rank_witness',
                     '--summary', str(summary), '--query-map', flag(argv, '--query-map'),
                     '--reference-map', flag(argv, '--reference-map'), '--query-ids', flag(argv, '--query-ids'),
                     '--reference-ids', flag(argv, '--reference-ids'), '--truth-dir', flag(argv, '--truth-dir'),
                     '--out', str(output)],
            'threads': 1, 'memory_gib': 2, 'seconds': 600, 'disk_gib': 0.25,
            'gpu': False, 'is_fit': False, 'expected_outputs': [str(output)],
        }
        witness_path = OUT / f'{witness_id}.job.json'
        jobs.append({
            'dataset_id': 'jina-multilingual', 'method': 'N2', 'training_rows': 2_000_000,
            'query_role': 'test_queries', 'reference_panel': panel,
            'score_publication': {'path': str(PUBLICATION), 'sha256': sha(PUBLICATION)},
            'score_gate': {'path': str(gate_path), 'sha256': sha(gate_path)},
            'score_spec': {'path': str(score_spec_path), 'sha256': sha(score_spec_path), 'id': score_id},
            'score_receipt': {'path': str(score_receipt_path), 'sha256': sha(score_receipt_path)},
            'score_summary': {'path': str(summary), 'sha256': sha(summary)},
            'witness_spec': {'path': str(witness_path), 'sha256': None, 'id': witness_id},
            'witness_output': str(output), 'witness_spec_body': witness_spec,
        })
    if seen != PANELS or len(jobs) != 3:
        raise ValueError(f'expected exactly three score panels; found {sorted(seen)}')

    for job in jobs:
        write_new(Path(job['witness_spec']['path']), job.pop('witness_spec_body'))
        job['witness_spec']['sha256'] = sha(Path(job['witness_spec']['path']))
    write_new(INVENTORY, {
        'schema': 'benchmark-jina-multilingual-2m-N2-sealed-scalar-witness-inventory-v1',
        'status': 'staged_pending_root_review', 'dataset_id': 'jina-multilingual', 'method': 'N2',
        'training_rows': 2_000_000,
        'runner': {'path': str(Path(__file__).resolve()), 'sha256': sha(Path(__file__).resolve())},
        'score_publication': {'path': str(PUBLICATION), 'sha256': sha(PUBLICATION)},
        'score_execution_closure': {'path': str(CLOSURE), 'sha256': sha(CLOSURE)},
        'witness_implementation': {'path': str(WITNESS), 'sha256': sha(WITNESS)}, 'jobs': jobs,
    })
    print(json.dumps({'inventory': str(INVENTORY), 'sha256': sha(INVENTORY), 'jobs': len(jobs)}, indent=2))


if __name__ == '__main__':
    main()
