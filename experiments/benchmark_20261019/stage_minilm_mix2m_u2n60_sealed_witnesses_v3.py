"""Stage witnesses for two accepted MiniLM sealed panels and the union retry."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path('/home/enjalot/code/latent-basemap')
PUBLICATION = ROOT / 'test-gates/minilm-mix-rowwise2m-U2-n60-score-publication-continuation-v1/publication.json'
RETRY_SPEC = ROOT / 'jobs/specs/minilm-mix-rowwise2m-U2-n60-test-union-retry-v2.job.json'
OUT = ROOT / 'reports/score-reviews/minilm-mix-rowwise2m-U2-n60-sealed-witnesses-v3'
SPECS = ROOT / 'jobs/specs/minilm-mix-rowwise2m-U2-n60-sealed-witnesses-v3'
WITNESS = REPO / 'experiments/benchmark_20261019/exact_map_rank_witness.py'
WITNESS_SHA = '61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c'
RETRY_SPEC_SHA = 'b1750b5430d9f7dd5ca7e8304b9fe2e3778d918025040d62de2e6216f4f1dcc7'


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def flag(argv: list[str], name: str) -> str:
    values = [argv[i + 1] for i, value in enumerate(argv[:-1]) if value == name]
    if len(values) != 1:
        raise ValueError(f'Expected exactly one {name}: {values}')
    return values[0]


def flags(argv: list[str]) -> dict[str, str]:
    if len(argv) < 4 or argv[1:3] != ['-m', 'experiments.benchmark_20261019.metrics']:
        raise ValueError(f'Unexpected scorer command: {argv[:4]}')
    if len(argv[3:]) % 2:
        raise ValueError('Scorer argv has unpaired flags')
    return dict(zip(argv[3::2], argv[4::2]))


def load_score_spec(path: Path, expected_sha: str) -> tuple[dict, dict, dict, Path, Path]:
    if sha(path) != expected_sha:
        raise ValueError(f'Score spec hash mismatch: {path}')
    spec = json.loads(path.read_text())
    argv = spec['argv']
    f = flags(argv)
    cfg = json.loads(f['--config'])
    if (cfg.get('dataset_id'), cfg.get('method'), cfg.get('training_rows'),
            cfg.get('query_role')) != ('minilm-mix', 'U2-n60', 2_000_000, 'test_queries'):
        raise ValueError(f'Wrong score identity in {path}')
    panel = cfg.get('reference_panel')
    if panel not in {'ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m'}:
        raise ValueError(f'Unexpected reference panel {panel!r}')
    if spec.get('expected_outputs') != [f['--out'] + '/summary.json']:
        raise ValueError(f'Unexpected summary output in {path}')
    summary = Path(spec['expected_outputs'][0])
    if not summary.is_file():
        raise FileNotFoundError(summary)
    receipt = ROOT / 'jobs' / spec['id'] / 'receipt.json'
    if not receipt.is_file():
        raise FileNotFoundError(receipt)
    receipt_obj = json.loads(receipt.read_text())
    if (receipt_obj.get('id') != spec['id'] or receipt_obj.get('status') != 'complete' or
            receipt_obj.get('returncode') != 0 or summary.as_posix() not in receipt_obj.get('expected_outputs', [])):
        raise ValueError(f'Score job did not complete with its summary: {receipt}')
    if receipt_obj.get('spec_sha256') != canonical_sha(spec):
        raise ValueError(f'Canonical score spec hash mismatch in receipt: {receipt}')
    return spec, f, cfg, summary, receipt


def write_new(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')


def main() -> None:
    if OUT.exists() or SPECS.exists():
        raise FileExistsError('Fresh Mini sealed witness v3 destinations already exist')
    if sha(WITNESS) != WITNESS_SHA:
        raise ValueError('Frozen scalar witness implementation changed')
    publication = json.loads(PUBLICATION.read_text())
    if publication.get('status') != 'published' or publication.get('test_scores_computed') is not False:
        raise ValueError('Sealed score publication is not valid')
    pub_jobs = publication.get('jobs', [])
    if len(pub_jobs) != 3:
        raise ValueError('Expected the exact three-panel published score gate')
    retry = json.loads(RETRY_SPEC.read_text())
    if sha(RETRY_SPEC) != RETRY_SPEC_SHA:
        raise ValueError('Authorized retry spec changed')
    if retry.get('id') != 'minilm-mix-rowwise2m-U2-n60-test-train_union_proj_3x_2m-retry-v2':
        raise ValueError('Unexpected union retry job identity')

    # Keep the two original successful scores from the published gate. Replace
    # only its original union attempt with the exact, admitted retry spec.
    original_specs = []
    original_union = None
    for item in pub_jobs:
        path = Path(item['path'])
        if sha(path) != item['sha256']:
            raise ValueError(f'Published score spec changed: {path}')
        score = json.loads(path.read_text())
        cfg = json.loads(flag(score['argv'], '--config'))
        if cfg.get('reference_panel') == 'train_union_proj_3x_2m':
            original_union = score
        else:
            original_specs.append((path, item['sha256']))
    if len(original_specs) != 2 or original_union is None:
        raise ValueError('Published gate did not contain exactly two non-union panels')
    retry_flags = flags(retry['argv'])
    original_flags = flags(original_union['argv'])
    if retry_flags.get('--config') != original_flags.get('--config'):
        raise ValueError('Retry changed the registered score identity/configuration')
    if {k: v for k, v in retry_flags.items() if k != '--out'} != {
            k: v for k, v in original_flags.items() if k != '--out'}:
        raise ValueError('Retry changed scorer inputs or numerical arguments')
    specs_to_use = original_specs + [(RETRY_SPEC, RETRY_SPEC_SHA)]
    entries = []
    seen = set()
    for score_spec_path, score_spec_sha in specs_to_use:
        score, f, cfg, summary, score_receipt = load_score_spec(score_spec_path, score_spec_sha)
        panel = cfg['reference_panel']
        if panel in seen:
            raise ValueError(f'Duplicate panel {panel}')
        seen.add(panel)
        out = OUT / f'{panel}.json'
        witness_id = f"minilm-mix-rowwise2m-U2-n60-test-{panel}-scalar-witness-v3"
        witness_spec = {
            'id': witness_id,
            'argv': [
                str(REPO / '.venv/bin/python'), '-m',
                'experiments.benchmark_20261019.exact_map_rank_witness',
                '--summary', str(summary),
                '--query-map', f['--query-map'],
                '--reference-map', f['--reference-map'],
                '--query-ids', f['--query-ids'],
                '--reference-ids', f['--reference-ids'],
                '--truth-dir', f['--truth-dir'],
                '--out', str(out),
            ],
            'threads': 1, 'memory_gib': 2, 'seconds': 600, 'disk_gib': 0.25,
            'gpu': False, 'is_fit': False, 'expected_outputs': [str(out)],
        }
        spec_path = SPECS / f'{witness_id}.job.json'
        write_new(spec_path, witness_spec)
        entries.append({
            'dataset_id': 'minilm-mix', 'method': 'U2-n60', 'training_rows': 2_000_000,
            'query_role': 'test_queries', 'reference_panel': panel,
            'score_spec': {'path': str(score_spec_path), 'sha256': sha(score_spec_path), 'id': score['id']},
            'score_receipt': {'path': str(score_receipt), 'sha256': sha(score_receipt)},
            'score_summary': {'path': str(summary), 'sha256': sha(summary)},
            'witness_spec': {'path': str(spec_path), 'sha256': sha(spec_path), 'id': witness_id},
            'witness_output': str(out),
        })
    if seen != {'ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m'}:
        raise ValueError(f'Incomplete panel set {seen}')
    inventory = {
        'schema': 'minilm-mix-rowwise2m-U2-n60-sealed-scalar-witness-inventory-v3',
        'status': 'staged-and-guarded', 'dataset_id': 'minilm-mix', 'method': 'U2-n60',
        'training_rows': 2_000_000,
        'publication': {'path': str(PUBLICATION), 'sha256': sha(PUBLICATION)},
        'union_retry_spec': {'path': str(RETRY_SPEC), 'sha256': sha(RETRY_SPEC), 'id': retry['id']},
        'witness_implementation': {'path': str(WITNESS), 'sha256': sha(WITNESS)},
        'entries': entries,
    }
    path = OUT / 'inventory.json'
    write_new(path, inventory)
    print(json.dumps({'inventory': str(path), 'sha256': sha(path), 'panel_count': len(entries)}, indent=2))


if __name__ == '__main__':
    main()
