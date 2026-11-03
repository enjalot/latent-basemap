"""Bind accepted FineWeb 2M U2-n60 public scores and exact scalar witnesses."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

R = Path('/data2/latent-basemap-research/benchmark-20261019')
REVIEW = R / 'reports/score-reviews'
SCORES = REVIEW / 'minilm-wikipedia-en-rowwise2m-U2-n60-public-score-job-inventory-v4.json'
WITNESSES = REVIEW / 'minilm-wikipedia-en-rowwise2m-U2-n60-public-witness-inventory-v4.json'
OUT = REVIEW / 'minilm-wikipedia-en-rowwise2m-U2-n60-dev-fitted-review-packets-v1'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind(path: Path) -> dict:
    path = path.resolve()
    return {'path': str(path), 'sha256': sha(path)}


def write_new(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    scores = json.loads(SCORES.read_text())
    witnesses = json.loads(WITNESSES.read_text())
    if (scores.get('dataset_id'), scores.get('training_rows'), scores.get('method')) != ('minilm-wikipedia-en', 2_000_000, 'U2-n60'):
        raise ValueError('score inventory identity mismatch')
    if (witnesses.get('dataset_id'), witnesses.get('training_rows'), witnesses.get('method')) != ('minilm-wikipedia-en', 2_000_000, 'U2-n60'):
        raise ValueError('witness inventory identity mismatch')
    if sha(Path(witnesses['implementation']['path'])) != witnesses['implementation']['sha256']:
        raise ValueError('witness implementation digest mismatch')
    if len(scores.get('entries', [])) != 6 or len(witnesses.get('entries', [])) != 6:
        raise ValueError('expected six score and witness entries')
    witness_by_key = {(x['query_role'], x['reference_panel']): x for x in witnesses['entries']}
    expected = {(q, p) for q in ('dev_queries', 'fitted_train_prefix4096')
                for p in ('ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m')}
    if {(x['query_role'], x['reference_panel']) for x in scores['entries']} != expected:
        raise ValueError('score inventory does not cover registered panels')
    panels, executions = [], []
    impls = set()
    for s in scores['entries']:
        key = (s['query_role'], s['reference_panel'])
        w = witness_by_key.get(key)
        if w is None or w.get('score_job_id') != s['id'] or Path(w['score_summary']).resolve() != Path(s['output']).resolve():
            raise ValueError(f'witness does not bind score panel {key}')
        score_spec, witness_spec = Path(s['spec_path']), Path(w['spec_path'])
        summary, witness_output = Path(s['output']), Path(w['output'])
        score_receipt = R / 'jobs' / s['id'] / 'receipt.json'
        witness_receipt = R / 'jobs' / w['id'] / 'receipt.json'
        for p in (score_spec, witness_spec, summary, witness_output, score_receipt, witness_receipt):
            if not p.is_file():
                raise FileNotFoundError(p)
        ss, ws = json.loads(score_spec.read_text()), json.loads(witness_spec.read_text())
        sr, wr = json.loads(score_receipt.read_text()), json.loads(witness_receipt.read_text())
        sm, wt = json.loads(summary.read_text()), json.loads(witness_output.read_text())
        if sha(score_spec) != s['spec_sha256'] or ss.get('id') != s['id']:
            raise ValueError(f'score spec binding mismatch {key}')
        if sha(witness_spec) != w['spec_sha256'] or ws.get('id') != w['id']:
            raise ValueError(f'witness spec binding mismatch {key}')
        if sr.get('status') != 'complete' or sr.get('returncode') != 0 or sr.get('id') != s['id']:
            raise ValueError(f'score scheduler receipt failed {key}')
        if wr.get('status') != 'complete' or wr.get('returncode') != 0 or wr.get('id') != w['id']:
            raise ValueError(f'witness scheduler receipt failed {key}')
        if str(summary.resolve()) not in ss.get('expected_outputs', []) or str(summary.resolve()) not in sr.get('expected_outputs', []):
            raise ValueError(f'score summary not receipt-bound {key}')
        if str(witness_output.resolve()) not in wr.get('expected_outputs', []):
            raise ValueError(f'witness output not receipt-bound {key}')
        if wt.get('status') != 'passed' or wt.get('comparison_identity') != sm.get('comparison_identity'):
            raise ValueError(f'scalar witness failed score identity {key}')
        impl = wt.get('implementation', {}).get('sha256')
        if not impl:
            raise ValueError(f'witness implementation missing {key}')
        impls.add(impl)
        panels.append({'summary': bind(summary), 'witness': bind(witness_output),
                       'arithmetic_output': str(OUT / f'{key[0]}__{key[1]}-arithmetic.json')})
        executions.append({
            'query_role': key[0], 'reference_panel': key[1],
            'score': {'id': s['id'], 'spec_path': str(score_spec.resolve()), 'spec_sha256': sha(score_spec),
                      'receipt_path': str(score_receipt), 'receipt_sha256': sha(score_receipt),
                      'summary_path': str(summary.resolve()), 'summary_sha256': sha(summary)},
            'witness': {'id': w['id'], 'spec_path': str(witness_spec.resolve()), 'spec_sha256': sha(witness_spec),
                        'receipt_path': str(witness_receipt), 'receipt_sha256': sha(witness_receipt),
                        'output_path': str(witness_output.resolve()), 'output_sha256': sha(witness_output)},
        })
    if len(impls) != 1:
        raise ValueError('witness implementation changed across panels')
    OUT.mkdir(parents=True)
    coord_out = OUT / 'coordinate-review.json'
    bundle_out = OUT / 'bundle-review.json'
    exec_inventory = OUT / 'execution-inventory.json'
    exec_request = OUT / 'execution-request.json'
    coord_in = OUT / 'coordinate-review.inputs.json'
    bundle_in = OUT / 'bundle-review.inputs.json'
    write_new(coord_in, {'output': str(coord_out), 'panels': [
        {'summary': p['summary'], 'witness': p['witness']} for p in panels]})
    write_new(bundle_in, {'campaign_root': str(R), 'output': str(bundle_out),
                          'reviewed_witness_implementation_sha256': sorted(impls), 'panels': panels})
    write_new(exec_inventory, {'schema': 'manager-score-execution-inventory-v1', 'status': 'complete',
                               'dataset_id': 'minilm-wikipedia-en', 'entries': executions})
    write_new(exec_request, {'packets': [{'inventory': str(exec_inventory),
        'reviews': {'U2-n60': {'coordinate': str(coord_out), 'arithmetic': str(bundle_out)}}}]})
    write_new(OUT / 'staging-receipt.json', {
        'schema': 'fineweb2m-U2-n60-review-packet-staging-v1', 'status': 'complete_pending_manager_review',
        'score_inventory': bind(SCORES), 'witness_inventory': bind(WITNESSES),
        'coordinate_inputs': bind(coord_in), 'bundle_inputs': bind(bundle_in),
        'execution_inventory': bind(exec_inventory), 'execution_request': bind(exec_request),
    })
    print(json.dumps({'status': 'complete', 'output_dir': str(OUT),
                      'coordinate_inputs': bind(coord_in), 'bundle_inputs': bind(bundle_in),
                      'execution_inventory': bind(exec_inventory), 'execution_request': bind(exec_request)}, sort_keys=True))


if __name__ == '__main__':
    main()
