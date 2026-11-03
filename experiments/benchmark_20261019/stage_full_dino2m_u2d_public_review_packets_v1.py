"""Stage exact six-panel Full DINO 2M U2-d public score review inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

R = Path('/data2/latent-basemap-research/benchmark-20261019')
REV = R / 'reports/score-reviews'
OUT = REV / 'monet-dino-full-U2-d-dev-fitted-review-packets-v1'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind(path: Path) -> dict:
    path = path.resolve()
    return {'path': str(path), 'sha256': sha(path)}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def entry_from_job(job_id: str, role: str, panel: str, *, kind: str) -> dict:
    spec_path = R / 'jobs/specs' / (job_id + '.job.json')
    if not spec_path.is_file():
        candidates = list((R / 'jobs/specs').rglob(job_id + '.job.json'))
        if len(candidates) != 1:
            raise FileNotFoundError(f'cannot uniquely resolve {job_id}: {candidates}')
        spec_path = candidates[0]
    spec = load(spec_path)
    receipt_path = R / 'jobs' / job_id / 'receipt.json'
    output = Path(spec['expected_outputs'][0])
    if not receipt_path.is_file() or not output.is_file():
        raise FileNotFoundError(f'incomplete {kind} execution {job_id}')
    receipt = load(receipt_path)
    if receipt.get('status') != 'complete' or receipt.get('returncode') != 0 or receipt.get('id') != job_id:
        raise ValueError(f'non-successful {kind} receipt {job_id}')
    if str(output.resolve()) not in receipt.get('expected_outputs', []):
        raise ValueError(f'{kind} output not bound by scheduler receipt {job_id}')
    return {'id': job_id, 'spec_path': str(spec_path.resolve()), 'spec_sha256': sha(spec_path),
            'output': str(output.resolve()), 'query_role': role, 'reference_panel': panel}


def write_new(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    score_devin = REV / 'monet-dino-full-rowwise2m-U2-d-dev-score-inventory-v2.json'
    witness_devin = REV / 'monet-dino-full-rowwise2m-U2-d-dev-witness-inventory-v2.json'
    score_fit = REV / 'monet-dino-full-rowwise2m-U2-d-fitted-score-inventory-v1.json'
    witness_fit = REV / 'monet-dino-full-rowwise2m-U2-d-fitted-witness-inventory-v1.json'
    source_scores = load(score_devin); source_witnesses = load(witness_devin)
    fitted_scores = load(score_fit); fitted_witnesses = load(witness_fit)
    retry_score = 'monet-dino-full-rowwise2m-U2-d-dev_queries-ref_train_2m-score-dev-v3-retry-v1'
    retry_witness = retry_score + '-scalar-witness-v1'
    panels = ('ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m')
    score_entries, witness_entries = [], []
    for panel in panels:
        if panel == 'ref_train_2m':
            score_entries.append(entry_from_job(retry_score, 'dev_queries', panel, kind='score'))
            witness_entries.append(entry_from_job(retry_witness, 'dev_queries', panel, kind='witness'))
        else:
            se = next(x for x in source_scores['entries'] if x['reference_panel'] == panel)
            we = next(x for x in source_witnesses['entries'] if x['reference_panel'] == panel)
            score_entries.append(entry_from_job(se['id'], 'dev_queries', panel, kind='score'))
            witness_entries.append(entry_from_job(we['id'], 'dev_queries', panel, kind='witness'))
    for panel in panels:
        se = next(x for x in fitted_scores['entries'] if x['reference_panel'] == panel)
        we = next(x for x in fitted_witnesses['entries'] if x['reference_panel'] == panel)
        score_entries.append(entry_from_job(se['id'], 'fitted_train_prefix4096', panel, kind='score'))
        witness_entries.append(entry_from_job(we['id'], 'fitted_train_prefix4096', panel, kind='witness'))

    expected = {(q, p) for q in ('dev_queries', 'fitted_train_prefix4096') for p in panels}
    if {(x['query_role'], x['reference_panel']) for x in score_entries} != expected:
        raise ValueError('score cells do not cover exact registered panel set')
    witness_by = {(x['query_role'], x['reference_panel']): x for x in witness_entries}
    impls, review_panels, executions = set(), [], []
    for score in score_entries:
        key = (score['query_role'], score['reference_panel'])
        witness = witness_by[key]
        summary = Path(score['output']); witness_output = Path(witness['output'])
        sm, wt = load(summary), load(witness_output)
        if wt.get('status') != 'passed' or wt.get('comparison_identity') != sm.get('comparison_identity'):
            raise ValueError(f'scalar witness failed/mismatched {key}')
        impl = wt.get('implementation', {}).get('sha256')
        if not impl:
            raise ValueError(f'missing witness implementation {key}')
        impls.add(impl)
        arithmetic = OUT / f'{key[0]}__{key[1]}-arithmetic.json'
        review_panels.append({'summary': bind(summary), 'witness': bind(witness_output),
                              'arithmetic_output': str(arithmetic)})
        score_receipt = R / 'jobs' / score['id'] / 'receipt.json'
        witness_receipt = R / 'jobs' / witness['id'] / 'receipt.json'
        executions.append({'query_role': key[0], 'reference_panel': key[1],
            'score': {'id': score['id'], 'spec_path': score['spec_path'], 'spec_sha256': score['spec_sha256'],
                      'receipt_path': str(score_receipt), 'receipt_sha256': sha(score_receipt),
                      'summary_path': str(summary), 'summary_sha256': sha(summary)},
            'witness': {'id': witness['id'], 'spec_path': witness['spec_path'], 'spec_sha256': witness['spec_sha256'],
                        'receipt_path': str(witness_receipt), 'receipt_sha256': sha(witness_receipt),
                        'output_path': str(witness_output), 'output_sha256': sha(witness_output)}})
    if len(impls) != 1:
        raise ValueError('scalar witness implementation changed across panels')

    OUT.mkdir(parents=True)
    coordinate = OUT / 'coordinate-review.json'
    bundle = OUT / 'bundle-review.json'
    coord_inputs = OUT / 'coordinate-review.inputs.json'
    bundle_inputs = OUT / 'bundle-review.inputs.json'
    inventory = OUT / 'execution-inventory.json'
    request = OUT / 'execution-request.json'
    write_new(coord_inputs, {'output': str(coordinate), 'panels': [
        {'summary': x['summary'], 'witness': x['witness']} for x in review_panels]})
    write_new(bundle_inputs, {'campaign_root': str(R), 'output': str(bundle),
        'reviewed_witness_implementation_sha256': sorted(impls), 'panels': review_panels})
    write_new(inventory, {'schema': 'manager-score-execution-inventory-v1', 'status': 'complete',
        'dataset_id': 'monet-dino-full', 'entries': executions})
    write_new(request, {'packets': [{'inventory': str(inventory),
        'reviews': {'U2-d': {'coordinate': str(coordinate), 'arithmetic': str(bundle)}}}]})
    write_new(OUT / 'staging-receipt.json', {'schema': 'manager-full-dino2m-U2-d-public-review-staging-v1',
        'status': 'complete_pending_manager_review', 'score_inputs': [bind(score_devin), bind(score_fit)],
        'witness_inputs': [bind(witness_devin), bind(witness_fit)],
        'coordinate_inputs': bind(coord_inputs), 'bundle_inputs': bind(bundle_inputs),
        'execution_inventory': bind(inventory), 'execution_request': bind(request),
        'retry_score': {'id': retry_score, 'receipt': bind(R/'jobs'/retry_score/'receipt.json')},
        'retry_witness': {'id': retry_witness, 'receipt': bind(R/'jobs'/retry_witness/'receipt.json')}})
    print(json.dumps({'status':'complete','output_dir':str(OUT),'coordinate_inputs':bind(coord_inputs),
        'bundle_inputs':bind(bundle_inputs),'execution_inventory':bind(inventory),
        'execution_request':bind(request),'staging_receipt':bind(OUT/'staging-receipt.json')}, sort_keys=True))


if __name__ == '__main__':
    main()
