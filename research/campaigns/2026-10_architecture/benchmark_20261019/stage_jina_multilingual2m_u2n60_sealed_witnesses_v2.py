"""Stage exact scalar-witness specs for Jina U2-n60 2M sealed scores.

The stager binds the published score jobs and derives all witness arguments
from those immutable specs. It does not read score arrays or run witnesses.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path('/home/enjalot/code/latent-basemap')
PUBLICATION = ROOT/'test-gates/jina-multilingual-rowwise2m-U2-n60-score-publication-continuation-v1/publication.json'
SPEC_DIR = ROOT/'jobs/specs/jina-multilingual-rowwise2m-U2-n60-sealed-witnesses-v2'
OUTPUT_DIR = ROOT/'reports/score-reviews/jina-multilingual-rowwise2m-U2-n60-sealed-witnesses-v2'
INVENTORY = ROOT/'reports/score-reviews/jina-multilingual-rowwise2m-U2-n60-sealed-witness-inventory-v2.json'
WITNESS = REPO/'experiments/benchmark_20261019/exact_map_rank_witness.py'
PANELS = {'ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m'}

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def flag(argv: list[str], name: str) -> str:
    i = argv.index('--'+name)
    if i + 1 >= len(argv): raise ValueError(f'missing value for --{name}')
    return argv[i+1]

def write_new(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True); f.write('\n')

def main() -> None:
    if SPEC_DIR.exists() or OUTPUT_DIR.exists() or INVENTORY.exists():
        raise FileExistsError('fresh sealed-witness namespace already exists')
    pub = json.loads(PUBLICATION.read_text())
    if pub.get('status') != 'published' or pub.get('test_scores_computed') is not False:
        raise ValueError('sealed score publication is not in the expected state')
    gate = pub['gate']; gate_path = Path(gate['path'])
    if sha(gate_path) != gate['sha256']: raise ValueError('published gate digest mismatch')
    jobs = []; seen = set()
    for item in pub['jobs']:
        score_spec_path = Path(item['path'])
        if sha(score_spec_path) != item['sha256']: raise ValueError('published score spec digest mismatch')
        score = json.loads(score_spec_path.read_text()); argv = score['argv']
        config = json.loads(flag(argv, 'config'))
        identity = (config.get('dataset_id'), config.get('method'), config.get('training_rows'), config.get('query_role'))
        if identity != ('jina-multilingual', 'U2-n60', 2_000_000, 'test_queries'):
            raise ValueError(f'unexpected score identity: {identity}')
        panel = config['reference_panel']
        if panel not in PANELS or panel in seen: raise ValueError(f'unexpected/duplicate panel {panel}')
        seen.add(panel)
        if len(score.get('expected_outputs', [])) != 1 or not score['expected_outputs'][0].endswith('/summary.json'):
            raise ValueError('published score must bind one summary output')
        summary = Path(score['expected_outputs'][0]); score_id = score['id']
        witness_id = score_id + '-scalar-witness-v2'
        output = OUTPUT_DIR/f'{panel}.json'
        witness_spec_path = SPEC_DIR/f'{witness_id}.job.json'
        witness_spec = {'id': witness_id,
            'argv': [str(REPO/'.venv/bin/python'), '-m', 'experiments.benchmark_20261019.exact_map_rank_witness',
                '--summary', str(summary), '--query-map', flag(argv, 'query-map'),
                '--reference-map', flag(argv, 'reference-map'), '--query-ids', flag(argv, 'query-ids'),
                '--reference-ids', flag(argv, 'reference-ids'), '--truth-dir', flag(argv, 'truth-dir'),
                '--out', str(output)],
            'threads': 1, 'memory_gib': 2, 'disk_gib': 0.25, 'seconds': 600,
            'gpu': False, 'is_fit': False, 'expected_outputs': [str(output)]}
        write_new(witness_spec_path, witness_spec)
        score_receipt = ROOT/'jobs'/score_id/'receipt.json'
        jobs.append({'dataset_id':'jina-multilingual','method':'U2-n60','training_rows':2_000_000,
            'query_role':'test_queries','reference_panel':panel,
            'score_publication':{'path':str(PUBLICATION),'sha256':sha(PUBLICATION)},
            'score_gate':{'path':str(gate_path),'sha256':sha(gate_path)},
            'score_spec':{'path':str(score_spec_path),'sha256':sha(score_spec_path),'id':score_id},
            'score_receipt':{'path':str(score_receipt),'sha256':sha(score_receipt) if score_receipt.exists() else None},
            'score_summary':{'path':str(summary),'sha256':sha(summary) if summary.exists() else None},
            'witness_spec':{'path':str(witness_spec_path),'sha256':sha(witness_spec_path),'id':witness_id},
            'witness_output':str(output)})
    if seen != PANELS: raise ValueError(f'expected exact panel set, found {sorted(seen)}')
    write_new(INVENTORY, {'schema':'benchmark-jina-multilingual-2m-U2-n60-sealed-scalar-witness-inventory-v2',
        'status':'staged_pending_score_terminal','runner':{'path':str(Path(__file__).resolve()),'sha256':sha(Path(__file__))},
        'score_publication':{'path':str(PUBLICATION),'sha256':sha(PUBLICATION)},
        'witness_implementation':{'path':str(WITNESS),'sha256':sha(WITNESS)},'jobs':jobs})
    print(json.dumps({'status':'staged','inventory':str(INVENTORY),'sha256':sha(INVENTORY),
        'score_panels':sorted(seen),'completed_at_staging':[j['reference_panel'] for j in jobs if j['score_summary']['sha256']],
        'pending_at_staging':[j['reference_panel'] for j in jobs if not j['score_summary']['sha256']]},indent=2,sort_keys=True))

if __name__ == '__main__': main()
