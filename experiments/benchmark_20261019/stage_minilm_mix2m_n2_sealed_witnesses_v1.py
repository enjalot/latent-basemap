"""Stage MiniLM Mix 2M N2 sealed scalar-witness specs from the published scores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

R = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path('/home/enjalot/code/latent-basemap')
PUBLICATION = R / 'test-gates/minilm-mix-rowwise2m-N2-score-publication-v1/publication.json'
OUT = R / 'jobs/specs/minilm-mix-rowwise2m-N2-sealed-witnesses-v1'
OUTPUTS = R / 'reports/score-reviews/minilm-mix-rowwise2m-N2-sealed-witnesses-v1'
INVENTORY = R / 'reports/score-reviews/minilm-mix-rowwise2m-N2-sealed-witness-inventory-v1.json'
PANELS = ('ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def flags(argv: list[str]) -> dict[str, str]:
    if len(argv) < 4 or argv[1:3] != ['-m', 'experiments.benchmark_20261019.metrics']:
        raise ValueError(f'unexpected published score argv: {argv[:4]}')
    if len(argv[3:]) % 2:
        raise ValueError('published score argv has unpaired flag/value arguments')
    result: dict[str, str] = {}
    for flag, value in zip(argv[3::2], argv[4::2]):
        if not flag.startswith('--') or flag in result:
            raise ValueError(f'invalid or repeated score flag: {flag}')
        result[flag] = value
    return result


def main() -> None:
    if OUT.exists() or OUTPUTS.exists() or INVENTORY.exists():
        raise FileExistsError('Mini N2 sealed witness namespace already exists')
    publication = json.loads(PUBLICATION.read_text())
    if publication.get('status') != 'published' or publication.get('test_scores_computed') is not False:
        raise ValueError('Mini N2 score publication is not the expected published record')
    if sha(Path(publication['gate']['path'])) != publication['gate']['sha256']:
        raise ValueError('published score gate binding is stale')
    if len(publication.get('jobs', [])) != 3:
        raise ValueError('expected three published Mini N2 score jobs')
    OUT.mkdir(parents=True)
    OUTPUTS.mkdir(parents=True)
    entries = []
    seen = set()
    impl = REPO / 'experiments/benchmark_20261019/exact_map_rank_witness.py'
    impl_sha = sha(impl)
    for item in publication['jobs']:
        score_path = Path(item['path'])
        if sha(score_path) != item['sha256']:
            raise ValueError(f'published score spec hash mismatch: {score_path}')
        score = json.loads(score_path.read_text())
        f = flags(score['argv'])
        cfg = json.loads(f['--config'])
        if (cfg.get('dataset_id') != 'minilm-mix' or cfg.get('method') != 'N2'
                or cfg.get('training_rows') != 2_000_000 or cfg.get('query_role') != 'test_queries'):
            raise ValueError(f'score config identity mismatch: {score.get("id")}')
        panel = cfg.get('reference_panel')
        if panel not in PANELS or panel in seen:
            raise ValueError(f'invalid/duplicate published panel: {panel}')
        seen.add(panel)
        summary = Path(score['expected_outputs'][0])
        if len(score['expected_outputs']) != 1 or not str(summary).endswith('/summary.json'):
            raise ValueError(f'unexpected summary output for {score.get("id")}')
        wid = score['id'] + '-scalar-witness-v1'
        output = OUTPUTS / f'{panel}.json'
        spec = {
            'id': wid,
            'argv': [str(REPO / '.venv/bin/python'), '-m',
                     'experiments.benchmark_20261019.exact_map_rank_witness',
                     '--summary', str(summary), '--query-map', f['--query-map'],
                     '--reference-map', f['--reference-map'], '--query-ids', f['--query-ids'],
                     '--reference-ids', f['--reference-ids'], '--truth-dir', f['--truth-dir'],
                     '--out', str(output)],
            'threads': 1, 'memory_gib': 2, 'disk_gib': 0.25, 'seconds': 600,
            'gpu': False, 'is_fit': False, 'expected_outputs': [str(output)],
        }
        spec_path = OUT / f'{wid}.job.json'
        if output.exists():
            raise FileExistsError(output)
        spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + '\n')
        receipt_path = R / 'jobs' / score['id'] / 'receipt.json'
        score_complete = False
        if receipt_path.is_file() and summary.is_file():
            rec = json.loads(receipt_path.read_text())
            canonical = hashlib.sha256(json.dumps(score, sort_keys=True).encode()).hexdigest()
            score_complete = (rec.get('id') == score['id'] and rec.get('status') == 'complete'
                              and rec.get('returncode') == 0 and rec.get('spec_sha256') == canonical
                              and str(summary) in rec.get('expected_outputs', []))
        entries.append({
            'panel': panel,
            'score_publication': {'path': str(PUBLICATION), 'sha256': sha(PUBLICATION)},
            'score_spec': {'path': str(score_path), 'sha256': item['sha256'], 'id': score['id']},
            'score_receipt': {'path': str(receipt_path), 'sha256': sha(receipt_path) if receipt_path.exists() else None,
                              'complete_at_staging': score_complete},
            'score_summary': {'path': str(summary), 'sha256': sha(summary) if summary.exists() else None,
                              'complete_at_staging': score_complete},
            'witness_spec': {'path': str(spec_path), 'sha256': sha(spec_path), 'id': wid},
            'witness_output': str(output),
        })
    if seen != set(PANELS):
        raise ValueError(f'published score panels differ: {seen}')
    INVENTORY.write_text(json.dumps({
        'schema': 'minilm-mix-rowwise2m-N2-sealed-scalar-witness-inventory-v1',
        'status': 'staged_pending_score_completion_and_witness_execution',
        'training_rows': 2_000_000, 'dataset_id': 'minilm-mix', 'method': 'N2',
        'score_publication': {'path': str(PUBLICATION), 'sha256': sha(PUBLICATION)},
        'witness_implementation': {'path': str(impl), 'sha256': impl_sha},
        'entries': entries,
    }, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'inventory': str(INVENTORY), 'inventory_sha256': sha(INVENTORY),
                      'witness_specs': [{'path': x['witness_spec']['path'], 'sha256': x['witness_spec']['sha256'],
                                         'id': x['witness_spec']['id']} for x in entries]}, sort_keys=True))


if __name__ == '__main__':
    main()
