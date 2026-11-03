"""Stage exact MiniMix 2M U2-d public coordinate, arithmetic and execution inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
REV = ROOT / 'reports/score-reviews'
SCORES = REV / 'minilm-mix-rowwise2m-U2-d-public-score-job-inventory-v1.json'
WITNESSES = REV / 'minilm-mix-rowwise2m-U2-d-public-witness-inventory-v1.json'
PUBLICATION = ROOT / 'test-gates/minilm-mix-rowwise2m-U2-d-score-publication-v1/publication.json'
OUT = REV / 'minilm-mix-rowwise2m-U2-d-public-review-packets-v1'
WITNESS_SHA = '61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c'
PANELS = {(q, p) for q in ('dev_queries', 'fitted_train_prefix4096')
          for p in ('ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m')}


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
    if OUT.exists(): raise FileExistsError(OUT)
    score_doc, witness_doc, publication = (json.loads(p.read_text()) for p in (SCORES, WITNESSES, PUBLICATION))
    if (score_doc.get('dataset_id'), score_doc.get('training_rows'), score_doc.get('method')) != ('minilm-mix', 2_000_000, 'U2-d'):
        raise ValueError('score inventory context mismatch')
    if (witness_doc.get('dataset_id'), witness_doc.get('training_rows'), witness_doc.get('method')) != ('minilm-mix', 2_000_000, 'U2-d'):
        raise ValueError('witness inventory context mismatch')
    if sha(Path(witness_doc['implementation']['path'])) != WITNESS_SHA or witness_doc['implementation']['sha256'] != WITNESS_SHA:
        raise ValueError('witness implementation is not the qualified source')
    by_score = {(x['query_role'], x['reference_panel']): x for x in score_doc['entries']}
    by_witness = {(x['query_role'], x['reference_panel']): x for x in witness_doc['entries']}
    if set(by_score) != PANELS or set(by_witness) != PANELS:
        raise ValueError('score/witness panel sets are incomplete')
    pub_job_by_panel = {}
    for job in publication['jobs']:
        spec = json.loads(Path(job['path']).read_text())
        cfg = json.loads(spec['argv'][spec['argv'].index('--config') + 1])
        key = (cfg['query_role'], cfg['reference_panel'])
        if key in pub_job_by_panel: raise ValueError(f'duplicate published panel {key}')
        pub_job_by_panel[key] = (Path(job['path']).resolve(), job, spec)
    if set(pub_job_by_panel) != PANELS:
        raise ValueError('published score gate panel set mismatch')

    OUT.mkdir(parents=True)
    coord_out, coord_in = OUT / 'coordinate-review.json', OUT / 'coordinate-review.inputs.json'
    bundle_out, bundle_in = OUT / 'bundle-review.json', OUT / 'bundle-review.inputs.json'
    exec_inventory, exec_request = OUT / 'execution-inventory.json', OUT / 'execution-request.json'
    coord_panels, bundle_panels, executions = [], [], []
    for key in sorted(PANELS):
        score, witness = by_score[key], by_witness[key]
        if witness['score_job_id'] != score['id'] or Path(witness['score_summary']).resolve() != Path(score['output']).resolve():
            raise ValueError(f'witness-to-score inventory mismatch {key}')
        score_spec_path, jobref, score_spec = pub_job_by_panel[key]
        witness_spec_path, witness_out = Path(witness['spec_path']).resolve(), Path(witness['output']).resolve()
        summary = Path(score['output']).resolve()
        score_receipt, witness_receipt = ROOT/'jobs'/score['id']/'receipt.json', ROOT/'jobs'/witness['id']/'receipt.json'
        for p in (score_spec_path, witness_spec_path, summary, witness_out, score_receipt, witness_receipt):
            if not p.is_file(): raise FileNotFoundError(f'incomplete Mini public panel {key}: {p}')
        ss, ws = json.loads(score_spec_path.read_text()), json.loads(witness_spec_path.read_text())
        sr, wr = json.loads(score_receipt.read_text()), json.loads(witness_receipt.read_text())
        if sha(score_spec_path) != score['spec_sha256'] or ss.get('id') != score['id']:
            raise ValueError(f'score spec identity mismatch {key}')
        if sha(witness_spec_path) != witness['spec_sha256'] or ws.get('id') != witness['id']:
            raise ValueError(f'witness spec identity mismatch {key}')
        if sr.get('id') != score['id'] or sr.get('status') != 'complete' or sr.get('returncode') != 0:
            raise ValueError(f'score receipt not successful {key}')
        if str(summary) not in sr.get('expected_outputs', []) or str(summary) not in ss.get('expected_outputs', []):
            raise ValueError(f'score summary binding mismatch {key}')
        if wr.get('id') != witness['id'] or wr.get('status') != 'complete' or wr.get('returncode') != 0 or str(witness_out) not in wr.get('expected_outputs', []):
            raise ValueError(f'witness receipt not successful {key}')
        witness_output = json.loads(witness_out.read_text())
        summary_doc = json.loads(summary.read_text())
        if witness_output.get('status') != 'passed' or witness_output.get('comparison_identity') != summary_doc.get('comparison_identity'):
            raise ValueError(f'witness identity mismatch {key}')
        if witness_output.get('implementation', {}).get('sha256') != WITNESS_SHA:
            raise ValueError(f'witness implementation mismatch {key}')
        summary_binding, witness_binding = bind(summary), bind(witness_out)
        coord_panels.append({'summary': summary_binding, 'witness': witness_binding})
        bundle_panels.append({'summary': summary_binding, 'witness': witness_binding,
                              'arithmetic_output': str(OUT / f'{key[0]}__{key[1]}-arithmetic.json')})
        executions.append({'query_role': key[0], 'reference_panel': key[1],
            'score': {'id': score['id'], 'spec_path': str(score_spec_path), 'spec_sha256': sha(score_spec_path),
                      'receipt_path': str(score_receipt), 'receipt_sha256': sha(score_receipt),
                      'summary_path': str(summary), 'summary_sha256': sha(summary)},
            'witness': {'id': witness['id'], 'spec_path': str(witness_spec_path), 'spec_sha256': sha(witness_spec_path),
                        'receipt_path': str(witness_receipt), 'receipt_sha256': sha(witness_receipt),
                        'output_path': str(witness_out), 'output_sha256': sha(witness_out)}})
    write(coord_in, {'output': str(coord_out), 'panels': coord_panels})
    write(bundle_in, {'campaign_root': str(ROOT), 'output': str(bundle_out),
                      'reviewed_witness_implementation_sha256': [WITNESS_SHA], 'panels': bundle_panels})
    write(exec_inventory, {'schema': 'manager-score-execution-inventory-v1', 'status': 'complete',
                           'dataset_id': 'minilm-mix', 'training_rows': 2_000_000, 'method': 'U2-d',
                           'score_publication': bind(PUBLICATION), 'score_inventory': bind(SCORES),
                           'witness_inventory': bind(WITNESSES), 'entries': executions})
    write(exec_request, {'packets': [{'inventory': str(exec_inventory), 'score_publication': str(PUBLICATION),
                                      'reviews': {'U2-d': {'coordinate': str(coord_out), 'arithmetic': str(bundle_out)}}}]})
    index = OUT / 'staging-receipt.json'
    write(index, {'schema': 'minilm-mix-rowwise2m-U2-d-public-review-packet-v1', 'status': 'complete_pending_manager_review',
                  'publication': bind(PUBLICATION), 'score_inventory': bind(SCORES), 'witness_inventory': bind(WITNESSES),
                  'coordinate_inputs': bind(coord_in), 'bundle_inputs': bind(bundle_in),
                  'execution_inventory': bind(exec_inventory), 'execution_request': bind(exec_request),
                  'panel_count': len(PANELS)})
    print(json.dumps({'receipt': bind(index), 'coordinate_inputs': bind(coord_in), 'bundle_inputs': bind(bundle_in),
                      'execution_inventory': bind(exec_inventory), 'execution_request': bind(exec_request)}, indent=2))


if __name__ == '__main__':
    main()
