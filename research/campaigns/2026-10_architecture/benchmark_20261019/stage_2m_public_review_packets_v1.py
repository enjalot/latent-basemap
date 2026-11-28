"""Build public coordinate, bundle, and execution review packets from completed 2M scores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

R = Path('/data2/latent-basemap-research/benchmark-20261019')
REV = R / 'reports/score-reviews'
WITNESS_IMPL = '61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c'
FAMILIES = [
    ('monet-dino-pca768', 'N2', 'monet-dino-pca768-rowwise2m-N2-public-score-job-inventory-v2.json',
     'monet-dino-pca768-rowwise2m-N2-public-witness-inventory-v2.json',
     REV / 'monet-dino-pca768-rowwise2m-N2-public-dev-fitted-coordinate-review-v2.inputs.json',
     REV / 'pca768-2m-N2-public-review-packets-v1'),
    ('monet-dino-pca768', 'U2-n60', 'monet-dino-pca768-rowwise2m-U2-n60-public-score-job-inventory-v2.json',
     'monet-dino-pca768-rowwise2m-U2-n60-public-witness-inventory-v2.json', None,
     REV / 'pca768-2m-U2-n60-public-review-packets-v1'),
    ('jina-multilingual', 'U2-d', 'jina-multilingual-rowwise2m-U2-d-public-score-job-inventory-v5.json',
     'jina-multilingual-rowwise2m-U2-d-public-witness-inventory-v5.json', None,
     REV / 'jina-multilingual-2m-U2-d-public-review-packets-v1'),
]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def bind(p: Path) -> dict:
    p = p.resolve()
    return {'path': str(p), 'sha256': sha(p)}


def new_json(p: Path, value: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')


def stage(dataset: str, method: str, score_name: str, witness_name: str,
          coord_source: Path | None, out: Path) -> dict:
    scores_path, witnesses_path = REV / score_name, REV / witness_name
    scores, witnesses = json.loads(scores_path.read_text()), json.loads(witnesses_path.read_text())
    if (scores.get('dataset_id'), scores.get('training_rows'), scores.get('method')) != (dataset, 2_000_000, method):
        raise ValueError(f'score inventory mismatch: {scores_path}')
    if (witnesses.get('dataset_id'), witnesses.get('training_rows'), witnesses.get('method')) != (dataset, 2_000_000, method):
        raise ValueError(f'witness inventory mismatch: {witnesses_path}')
    if witnesses.get('implementation', {}).get('sha256') != WITNESS_IMPL or sha(Path(witnesses['implementation']['path'])) != WITNESS_IMPL:
        raise ValueError(f'witness implementation mismatch: {witnesses_path}')
    if len(scores.get('entries', [])) != 6 or len(witnesses.get('entries', [])) != 6 or out.exists():
        raise ValueError(f'incomplete inventory or output exists: {out}')
    w_by_key = {(e['query_role'], e['reference_panel']): e for e in witnesses['entries']}
    expected = {(q, p) for q in ('dev_queries', 'fitted_train_prefix4096')
                for p in ('ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m')}
    if set(w_by_key) != expected or {(e['query_role'], e['reference_panel']) for e in scores['entries']} != expected:
        raise ValueError('panel set mismatch')
    panels, executions, impls = [], [], set()
    for s in scores['entries']:
        key = (s['query_role'], s['reference_panel'])
        w = w_by_key[key]
        if w['score_job_id'] != s['id'] or Path(w['score_summary']).resolve() != Path(s['output']).resolve():
            raise ValueError(f'witness-to-score mismatch {key}')
        score_spec, witness_spec = Path(s['spec_path']), Path(w['spec_path'])
        summary, witness_output = Path(s['output']), Path(w['output'])
        score_receipt, witness_receipt = R / 'jobs' / s['id'] / 'receipt.json', R / 'jobs' / w['id'] / 'receipt.json'
        for p in (score_spec, witness_spec, summary, witness_output, score_receipt, witness_receipt):
            if not p.is_file(): raise FileNotFoundError(p)
        ss, ws = json.loads(score_spec.read_text()), json.loads(witness_spec.read_text())
        sr, wr = json.loads(score_receipt.read_text()), json.loads(witness_receipt.read_text())
        sm, wt = json.loads(summary.read_text()), json.loads(witness_output.read_text())
        if sha(score_spec) != s['spec_sha256'] or ss.get('id') != s['id']:
            raise ValueError(f'score spec not bound {key}')
        if sha(witness_spec) != w['spec_sha256'] or ws.get('id') != w['id']:
            raise ValueError(f'witness spec not bound {key}')
        if sr.get('id') != s['id'] or sr.get('status') != 'complete' or sr.get('returncode') != 0:
            raise ValueError(f'score receipt not successful {key}')
        if str(summary.resolve()) not in sr.get('expected_outputs', []) or str(summary.resolve()) not in ss.get('expected_outputs', []):
            raise ValueError(f'score summary not bound {key}')
        if wr.get('id') != w['id'] or wr.get('status') != 'complete' or wr.get('returncode') != 0 or str(witness_output.resolve()) not in wr.get('expected_outputs', []):
            raise ValueError(f'witness receipt not successful {key}')
        if wt.get('status') != 'passed' or wt.get('comparison_identity') != sm.get('comparison_identity'):
            raise ValueError(f'witness does not pass score identity {key}')
        impl = wt.get('implementation', {}).get('sha256')
        if impl != WITNESS_IMPL: raise ValueError(f'wrong witness implementation {key}')
        impls.add(impl)
        arithmetic = out / f'{key[0]}__{key[1]}-arithmetic.json'
        panels.append({'summary': bind(summary), 'witness': bind(witness_output), 'arithmetic_output': str(arithmetic)})
        executions.append({'query_role': key[0], 'reference_panel': key[1],
            'score': {'id': s['id'], 'spec_path': str(score_spec.resolve()), 'spec_sha256': sha(score_spec),
                      'receipt_path': str(score_receipt), 'receipt_sha256': sha(score_receipt),
                      'summary_path': str(summary.resolve()), 'summary_sha256': sha(summary)},
            'witness': {'id': w['id'], 'spec_path': str(witness_spec.resolve()), 'spec_sha256': sha(witness_spec),
                        'receipt_path': str(witness_receipt), 'receipt_sha256': sha(witness_receipt),
                        'output_path': str(witness_output.resolve()), 'output_sha256': sha(witness_output)}})
    if len(impls) != 1: raise ValueError('witness implementation varied')
    out.mkdir(parents=True)
    coord_out, bundle_out = out/'coordinate-review.json', out/'bundle-review.json'
    coord_in, bundle_in = out/'coordinate-review.inputs.json', out/'bundle-review.inputs.json'
    execution_inventory, execution_request = out/'execution-inventory.json', out/'execution-request.json'
    coord_obj = {'output': str(coord_out), 'panels': [{'summary': p['summary'], 'witness': p['witness']} for p in panels]}
    if coord_source:
        existing = json.loads(coord_source.read_text())
        coord_obj['output'] = existing.get('output')
        coord_out = Path(coord_obj['output'])
        if existing.get('panels') != coord_obj['panels'] or coord_out.exists():
            raise ValueError(f'preexisting coordinate input differs from exact current score/witness inputs: {coord_source}')
        coord_obj = existing
    new_json(coord_in, coord_obj)
    new_json(bundle_in, {'campaign_root': str(R), 'output': str(bundle_out),
                         'reviewed_witness_implementation_sha256': [WITNESS_IMPL], 'panels': panels})
    new_json(execution_inventory, {'schema': 'manager-score-execution-inventory-v1', 'status': 'complete',
                                   'dataset_id': dataset, 'training_rows': 2_000_000, 'method': method,
                                   'score_inventory': bind(scores_path), 'witness_inventory': bind(witnesses_path),
                                   'entries': executions})
    new_json(execution_request, {'packets': [{'inventory': str(execution_inventory),
                    'reviews': {method: {'coordinate': str(coord_out), 'arithmetic': str(bundle_out)}}}]})
    return {'dataset_id': dataset, 'method': method,
            'score_inventory': bind(scores_path), 'witness_inventory': bind(witnesses_path),
            'coordinate_inputs': bind(coord_in), 'bundle_inputs': bind(bundle_in),
            'execution_inventory': bind(execution_inventory), 'execution_request': bind(execution_request)}


def main():
    staged = [stage(*x) for x in FAMILIES]
    index = REV / 'pca-jina-2m-public-review-packet-index-v1.json'
    new_json(index, {'schema': 'pca-jina-2m-public-review-packet-index-v1', 'status': 'staged', 'families': staged})
    print(json.dumps({'index': bind(index), 'families': staged}, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
