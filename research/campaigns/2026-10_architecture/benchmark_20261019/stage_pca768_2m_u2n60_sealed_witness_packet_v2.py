"""Stage three dependency-bound scalar witnesses for the admitted PCA2M U2-n60 test scores."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
PUBLICATION = ROOT / 'test-gates/monet-dino-pca768-rowwise2m-U2-n60-score-publication-v4/publication.json'
TEMPLATE = ROOT / 'jobs/specs/larger-sealed-scalar-witnesses-v6/monet-dino-pca768-rowwise2m-U2-d-test-ref_train_2m-v1-scalar-witness-v6.job.json'
OUTDIR = ROOT / 'jobs/specs/monet-dino-pca768-rowwise2m-U2-n60-sealed-witness-stager-v2'
WITNESS_DIR = ROOT / 'reports/score-reviews/larger-sealed-scalar-witnesses-v8/monet-dino-pca768/2000000/U2-n60'
INVENTORY = ROOT / 'reports/score-reviews/monet-dino-pca768-rowwise2m-U2-n60-sealed-witness-inventory-v2.json'
RECEIPT = ROOT / 'reports/score-reviews/monet-dino-pca768-rowwise2m-U2-n60-sealed-witness-staging-v2.json'
PANELS = ('ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m')

def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def canonical_sha(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def arg(spec: dict, flag: str) -> str:
    argv = spec['argv']
    return argv[argv.index(flag) + 1]

def dump(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')

def main() -> None:
    for p in (PUBLICATION, TEMPLATE):
        if not p.is_file():
            raise FileNotFoundError(p)
    if OUTDIR.exists() or WITNESS_DIR.exists() or INVENTORY.exists() or RECEIPT.exists():
        raise FileExistsError('one or more PCA U2-n60 sealed witness v1 outputs already exist')
    publication = json.loads(PUBLICATION.read_text())
    if publication.get('status') != 'published' or publication.get('test_scores_computed') is not False:
        raise ValueError('score publication is not an unopened published gate')
    gate = publication['gate']; input_review = publication['input_review']
    for binding in (gate, input_review):
        p = Path(binding['path'])
        if sha(p) != binding['sha256']:
            raise ValueError(f'publication binding changed: {p}')
    template = json.loads(TEMPLATE.read_text())
    if template['argv'][2] != 'experiments.benchmark_20261019.exact_map_rank_witness':
        raise ValueError('wrong scalar witness template implementation')
    jobs = []
    publication_specs = {Path(x['path']).resolve(): x for x in publication['jobs']}
    OUTDIR.mkdir(parents=True)
    for panel in PANELS:
        score_path = ROOT / 'test-gates/monet-dino-pca768-rowwise2m-U2-n60-score-publication-v4' / f'monet-dino-pca768-rowwise2m-U2-n60-test-{panel}.job.json'
        if not score_path.is_file() or score_path.resolve() not in publication_specs:
            raise ValueError(f'score spec is absent from exact publication: {score_path}')
        published_spec = publication_specs[score_path.resolve()]
        if sha(score_path) != published_spec['sha256']:
            raise ValueError(f'published score spec SHA changed: {score_path}')
        score_spec = json.loads(score_path.read_text())
        score_id = score_spec['id']
        score_receipt_path = ROOT / 'jobs' / score_id / 'receipt.json'
        if not score_receipt_path.is_file():
            raise FileNotFoundError(score_receipt_path)
        score_receipt = json.loads(score_receipt_path.read_text())
        summary_path = Path(score_spec['expected_outputs'][0])
        if (score_receipt.get('id') != score_id or score_receipt.get('status') != 'complete'
                or score_receipt.get('returncode') != 0
                or score_receipt.get('spec_sha256') != canonical_sha(score_spec)
                or str(summary_path) not in score_receipt.get('expected_outputs', [])
                or not summary_path.is_file()):
            raise ValueError(f'score receipt/summary is not complete and exact: {score_id}')
        score_cfg = json.loads(arg(score_spec, '--config'))
        if score_cfg.get('dataset_id') != 'monet-dino-pca768' or score_cfg.get('method') != 'U2-n60' or score_cfg.get('training_rows') != 2_000_000 or score_cfg.get('reference_panel') != panel or score_cfg.get('query_role') != 'test_queries':
            raise ValueError(f'score context mismatch: {score_id}')
        witness_id = f'monet-dino-pca768-rowwise2m-U2-n60-test-{panel}-v2-scalar-witness-v8'
        output = WITNESS_DIR / f'test_queries__{panel}.json'
        argv = list(template['argv'])
        for flag, value in {'--summary': str(summary_path), '--query-map': arg(score_spec, '--query-map'),
                            '--reference-map': arg(score_spec, '--reference-map'), '--query-ids': arg(score_spec, '--query-ids'),
                            '--reference-ids': arg(score_spec, '--reference-ids'), '--truth-dir': arg(score_spec, '--truth-dir'),
                            '--out': str(output)}.items():
            argv[argv.index(flag) + 1] = value
        witness = dict(template)
        witness.update({'id': witness_id, 'argv': argv, 'expected_outputs': [str(output)]})
        witness_path = OUTDIR / f'{witness_id}.job.json'
        dump(witness_path, witness)
        jobs.append({'dataset_id': 'monet-dino-pca768', 'method': 'U2-n60', 'query_role': 'test_queries',
                     'reference_panel': panel, 'training_rows': 2_000_000,
                     'score_gate': gate, 'score_publication': {'path': str(PUBLICATION), 'sha256': sha(PUBLICATION)},
                     'score_spec': {'id': score_id, 'path': str(score_path), 'sha256': sha(score_path)},
                     'score_receipt_at_staging': {'path': str(score_receipt_path), 'sha256': sha(score_receipt_path),
                                                  'status': 'complete', 'returncode': 0,
                                                  'spec_sha256': score_receipt['spec_sha256']},
                     'score_summary': {'complete_at_staging': True, 'present_at_staging': True,
                                       'path': str(summary_path), 'sha256': sha(summary_path)},
                     'witness_output': str(output),
                     'witness_spec': {'id': witness_id, 'path': str(witness_path), 'sha256': sha(witness_path)}})
    inventory = {'schema': 'benchmark-pca768-rowwise2m-U2-n60-sealed-scalar-witness-inventory-v2',
                 'status': 'staged_pending_manager_admission',
                 'runner': {'path': str(Path(__file__).resolve()), 'sha256': sha(Path(__file__))},
                 'witness_implementation': {'path': str(Path(__file__).with_name('exact_map_rank_witness.py').resolve()),
                                            'sha256': sha(Path(__file__).with_name('exact_map_rank_witness.py'))},
                 'publication': {'path': str(PUBLICATION), 'sha256': sha(PUBLICATION)}, 'jobs': jobs,
                 'test_values_opened': False}
    dump(INVENTORY, inventory)
    staging = {'schema': 'benchmark-pca768-rowwise2m-U2-n60-sealed-scalar-witness-staging-v2',
               'status': 'staged_pending_manager_admission',
               'inventory': {'path': str(INVENTORY), 'sha256': sha(INVENTORY)},
               'publication': {'path': str(PUBLICATION), 'sha256': sha(PUBLICATION)},
               'witness_job_count': len(jobs), 'test_values_opened': False}
    dump(RECEIPT, staging)
    print(json.dumps({'inventory': str(INVENTORY), 'inventory_sha256': sha(INVENTORY),
                      'staging_receipt': str(RECEIPT), 'staging_receipt_sha256': sha(RECEIPT),
                      'witness_jobs': [{'id': x['witness_spec']['id'], 'path': x['witness_spec']['path'],
                                        'sha256': x['witness_spec']['sha256']} for x in jobs]}, indent=2, sort_keys=True))

if __name__ == '__main__':
    main()
