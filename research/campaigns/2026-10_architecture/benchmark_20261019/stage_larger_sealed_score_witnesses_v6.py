"""Stage exact scalar-witness CLI jobs for already-published 2M/4M scores.

The runner reads publication and score job specs only. It does not read score
outputs or any source/test values, so witness jobs can be staged while their
score jobs are still running. The inventory marks which summary paths are
already present at staging time.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path('/home/enjalot/code/latent-basemap')
OUT = ROOT / 'jobs/specs/larger-sealed-scalar-witnesses-v6'
INVENTORY = ROOT / 'reports/score-reviews/larger-sealed-scalar-witness-job-inventory-v6.json'

PUBLICATIONS = [
    ROOT / 'test-gates/fineweb-rowwise2m-N2-score-publication-v1/publication.json',
    ROOT / 'test-gates/jina-fineweb-en-rowwise2m-U2-d-score-publication-v3/publication.json',
    ROOT / 'test-gates/jina-fineweb-en-rowwise2m-U2-n60-score-publication-v3/publication.json',
    ROOT / 'test-gates/minilm-wikipedia-en-rowwise2m-U2-d-score-publication-v3/publication.json',
    ROOT / 'test-gates/minilm-wikipedia-en-rowwise2m-U2-n60-score-publication-v3/publication.json',
    ROOT / 'test-gates/monet-dino-pca768-rowwise2m-U2-d-score-publication-v3/publication.json',
]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_new(path: Path, data: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def flags_from_argv(argv: list[str]) -> dict[str, list[str]]:
    if len(argv) < 4 or argv[1:3] != ['-m', 'experiments.benchmark_20261019.metrics']:
        raise ValueError(f'Unexpected published score command: {argv[:4]}')
    if len(argv[3:]) % 2:
        raise ValueError('Published score argv has unpaired CLI flags')
    result: dict[str, list[str]] = {}
    for flag, value in zip(argv[3::2], argv[4::2]):
        if not flag.startswith('--'):
            raise ValueError(f'Invalid CLI flag {flag!r}')
        result.setdefault(flag, []).append(value)
    return result


def one(flags: dict[str, list[str]], name: str) -> str:
    values = flags.get('--' + name, [])
    if len(values) != 1:
        raise ValueError(f'Expected one --{name}, got {len(values)}')
    return values[0]


def main() -> None:
    if OUT.exists() or INVENTORY.exists():
        raise FileExistsError('larger sealed witness v6 destinations already exist')
    jobs = []
    outputs = set()
    for publication_path in PUBLICATIONS:
        publication = json.loads(publication_path.read_text())
        if publication.get('status') != 'published' or publication.get('test_scores_computed') is not False:
            raise ValueError(f'Invalid/incomplete score publication {publication_path}')
        gate = publication['gate']
        gate_path = Path(gate['path'])
        if sha(gate_path) != gate['sha256']:
            raise ValueError(f'Published score gate hash mismatch: {gate_path}')
        for item in publication['jobs']:
            score_spec_path = Path(item['path'])
            if sha(score_spec_path) != item['sha256']:
                raise ValueError(f'Published job spec hash mismatch: {score_spec_path}')
            score_spec = json.loads(score_spec_path.read_text())
            flags = flags_from_argv(score_spec['argv'])
            summary_candidates = score_spec['expected_outputs']
            if len(summary_candidates) != 1 or not summary_candidates[0].endswith('/summary.json'):
                raise ValueError(f'Unexpected published summary output: {summary_candidates}')
            summary = Path(summary_candidates[0])
            config = json.loads(one(flags, 'config'))
            method = config['method']
            dataset = config['dataset_id']
            panel = config['reference_panel']
            query_role = config['query_role']
            job_id = score_spec['id']
            witness_id = job_id + '-scalar-witness-v6'
            training_rows = int(config['training_rows'])
            output = ROOT / 'reports/score-reviews/larger-sealed-scalar-witnesses-v6' / dataset / f'{training_rows}' / method / f'{query_role}__{panel}.json'
            if str(output) in outputs or output.exists():
                raise ValueError(f'Witness output path collision or existing output: {output}')
            outputs.add(str(output))
            witness_spec = {
                'id': witness_id,
                'argv': [
                    str(REPO / '.venv/bin/python'), '-m',
                    'experiments.benchmark_20261019.exact_map_rank_witness',
                    '--summary', str(summary),
                    '--query-map', one(flags, 'query-map'),
                    '--reference-map', one(flags, 'reference-map'),
                    '--query-ids', one(flags, 'query-ids'),
                    '--reference-ids', one(flags, 'reference-ids'),
                    '--truth-dir', one(flags, 'truth-dir'),
                    '--out', str(output),
                ],
                'threads': 1,
                'memory_gib': 2,
                'disk_gib': 0.25,
                'seconds': 600,
                'gpu': False,
                'is_fit': False,
                'expected_outputs': [str(output)],
            }
            witness_path = OUT / f'{witness_id}.job.json'
            write_new(witness_path, witness_spec)
            score_receipt_path = ROOT / 'jobs' / job_id / 'receipt.json'
            score_complete = False
            if score_receipt_path.is_file():
                score_receipt = json.loads(score_receipt_path.read_text())
                score_complete = (score_receipt.get('id') == job_id and
                                  score_receipt.get('status') == 'complete' and
                                  score_receipt.get('returncode') == 0 and
                                  str(summary) in score_receipt.get('expected_outputs', []))
            jobs.append({
                'dataset_id': dataset,
                'method': method,
                'training_rows': training_rows,
                'query_role': query_role,
                'reference_panel': panel,
                'score_publication': {'path': str(publication_path), 'sha256': sha(publication_path)},
                'score_gate': {'path': str(gate_path), 'sha256': gate['sha256']},
                'score_spec': {'path': str(score_spec_path), 'sha256': item['sha256'], 'id': job_id},
                'score_summary': {'path': str(summary), 'present_at_staging': summary.is_file(),
                                  'complete_at_staging': score_complete,
                                  'sha256': sha(summary) if score_complete else None},
                'witness_spec': {'path': str(witness_path), 'sha256': sha(witness_path), 'id': witness_id},
                'witness_output': str(output),
            })
    write_new(INVENTORY, {
        'schema': 'benchmark-larger-sealed-scalar-witness-job-inventory-v6',
        'status': 'staged_pending_score_completion_and_witness_admission',
        'runner': {'path': str(Path(__file__).resolve()), 'sha256': sha(Path(__file__).resolve())},
        'score_publications': [
            {'path': str(p), 'sha256': sha(p), 'gate': json.loads(p.read_text())['gate']}
            for p in PUBLICATIONS
        ],
        'witness_implementation': {
            'path': str(Path(__file__).with_name('exact_map_rank_witness.py')),
            'sha256': sha(Path(__file__).with_name('exact_map_rank_witness.py')),
        },
        'jobs': jobs,
    })
    print(json.dumps({'inventory': str(INVENTORY), 'sha256': sha(INVENTORY), 'jobs': len(jobs)}, indent=2))


if __name__ == '__main__':
    main()
