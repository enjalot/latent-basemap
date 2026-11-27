"""Stage the six-panel MiniMix 2M U2-n60 public coordinate/arithmetic reviews.

This joins the original five successful score/witness panels with the admitted
fitted-union retry. It reads public score summaries and witness records only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
REV = ROOT / 'reports/score-reviews'
SCORES_V2 = REV / 'minilm-mix-rowwise2m-U2-n60-public-score-job-inventory-v2.json'
SCORES_RETRY = REV / 'minilm-mix-rowwise2m-U2-n60-public-retry-v3-inventory.json'
WITNESSES_V2 = REV / 'minilm-mix-rowwise2m-U2-n60-public-witness-inventory-v2.json'
WITNESSES_RETRY = REV / 'minilm-mix-rowwise2m-U2-n60-public-retry-v3-witness-inventory.json'
OUT = REV / 'minilm-mix-rowwise2m-U2-n60-public-review-packets-v1'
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


def inventory_by_panel(path: Path, retry_path: Path):
    base = json.loads(path.read_text())
    retry = json.loads(retry_path.read_text())
    for doc in (base, retry):
        if (doc.get('dataset_id'), doc.get('method'), doc.get('training_rows')) != (
                'minilm-mix', 'U2-n60', 2_000_000):
            raise ValueError(f'inventory identity mismatch: {path if doc is base else retry_path}')
    rows = list(base.get('entries', []))
    retry_rows = retry.get('entries', [])
    if len(retry_rows) != 1:
        raise ValueError('retry inventory must contain exactly the fitted-union replacement')
    replacement = retry_rows[0]
    key = (replacement.get('query_role'), replacement.get('reference_panel'))
    if key != ('fitted_train_prefix4096', 'train_union_proj_3x_2m'):
        raise ValueError('retry entry is not the registered fitted-union panel')
    keys = [(x.get('query_role'), x.get('reference_panel')) for x in rows]
    if len(keys) != len(set(keys)) or key not in keys:
        raise ValueError('base inventory is duplicated or missing the superseded panel')
    rows[keys.index(key)] = replacement
    if set((x['query_role'], x['reference_panel']) for x in rows) != PANELS:
        raise ValueError('combined public panel set is incomplete')
    return rows, base, retry


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    scores, scores_base, scores_retry = inventory_by_panel(SCORES_V2, SCORES_RETRY)
    witnesses, witness_base, witness_retry = inventory_by_panel(WITNESSES_V2, WITNESSES_RETRY)
    witness_meta = (witness_base.get('implementation') or {})
    retry_meta = (witness_retry.get('implementation') or {})
    if witness_meta.get('sha256') != WITNESS_SHA or retry_meta.get('sha256') != WITNESS_SHA:
        raise ValueError('scalar witness inventories do not bind the qualified implementation')
    if sha(Path(witness_meta['path'])) != WITNESS_SHA or sha(Path(retry_meta['path'])) != WITNESS_SHA:
        raise ValueError('current scalar witness implementation hash mismatch')

    by_score = {(x['query_role'], x['reference_panel']): x for x in scores}
    by_witness = {(x['query_role'], x['reference_panel']): x for x in witnesses}
    if set(by_score) != PANELS or set(by_witness) != PANELS:
        raise ValueError('combined score/witness panels are incomplete')
    OUT.mkdir(parents=True)
    coord_out, coord_in = OUT / 'coordinate-review.json', OUT / 'coordinate-review.inputs.json'
    bundle_out, bundle_in = OUT / 'bundle-review.json', OUT / 'bundle-review.inputs.json'
    exec_inventory, exec_request = OUT / 'execution-inventory.json', OUT / 'execution-request.json'
    coord_panels, bundle_panels, executions = [], [], []
    for key in sorted(PANELS):
        score, witness = by_score[key], by_witness[key]
        if witness.get('score_job_id') != score.get('id') or Path(witness['score_summary']).resolve() != Path(score['output']).resolve():
            raise ValueError(f'witness-to-score inventory mismatch for {key}')
        score_spec_path = Path(score['spec_path']).resolve()
        witness_spec_path = Path(witness['spec_path']).resolve()
        summary, witness_out = Path(score['output']).resolve(), Path(witness['output']).resolve()
        score_receipt = ROOT / 'jobs' / score['id'] / 'receipt.json'
        witness_receipt = ROOT / 'jobs' / witness['id'] / 'receipt.json'
        for p in (score_spec_path, witness_spec_path, summary, witness_out, score_receipt, witness_receipt):
            if not p.is_file():
                raise FileNotFoundError(f'incomplete public panel {key}: {p}')
        score_spec = json.loads(score_spec_path.read_text())
        witness_spec = json.loads(witness_spec_path.read_text())
        sr, wr = json.loads(score_receipt.read_text()), json.loads(witness_receipt.read_text())
        if score_spec.get('id') != score['id'] or sha(score_spec_path) != score.get('spec_sha256'):
            raise ValueError(f'score spec identity mismatch for {key}')
        if sr.get('id') != score['id'] or sr.get('status') != 'complete' or sr.get('returncode') != 0:
            raise ValueError(f'score receipt is not successful for {key}')
        canonical_spec_sha = hashlib.sha256(json.dumps(score_spec, sort_keys=True).encode()).hexdigest()
        if sr.get('spec_sha256') != canonical_spec_sha:
            raise ValueError(f'score receipt does not bind the current spec for {key}')
        if str(summary) not in score_spec.get('expected_outputs', []) or str(summary) not in sr.get('expected_outputs', []):
            raise ValueError(f'summary path is not bound by score spec and receipt for {key}')
        if witness_spec.get('id') != witness['id'] or sha(witness_spec_path) != witness.get('spec_sha256'):
            raise ValueError(f'witness spec mismatch for {key}')
        if wr.get('id') != witness['id'] or wr.get('status') != 'complete' or wr.get('returncode') != 0:
            raise ValueError(f'witness receipt is not successful for {key}')
        if str(witness_out) not in wr.get('expected_outputs', []):
            raise ValueError(f'witness output is not bound by its receipt for {key}')
        summary_doc, witness_doc = json.loads(summary.read_text()), json.loads(witness_out.read_text())
        if (witness_doc.get('status') != 'passed'
                or witness_doc.get('comparison_identity') != summary_doc.get('comparison_identity')
                or witness_doc.get('implementation', {}).get('sha256') != WITNESS_SHA):
            raise ValueError(f'witness does not verify this public score panel {key}')
        sb, wb = bind(summary), bind(witness_out)
        coord_panels.append({'summary': sb, 'witness': wb})
        bundle_panels.append({'summary': sb, 'witness': wb,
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
                           'dataset_id': 'minilm-mix', 'training_rows': 2_000_000, 'method': 'U2-n60',
                           'score_inventories': [bind(SCORES_V2), bind(SCORES_RETRY)],
                           'witness_inventories': [bind(WITNESSES_V2), bind(WITNESSES_RETRY)],
                           'entries': executions})
    write(exec_request, {'packets': [{'inventory': str(exec_inventory),
                                      'reviews': {'U2-n60': {'coordinate': str(coord_out), 'arithmetic': str(bundle_out)}}}]})
    receipt = OUT / 'staging-receipt.json'
    write(receipt, {'schema': 'minilm-mix-rowwise2m-U2-n60-public-review-packet-v1',
                    'status': 'complete_pending_manager_review',
                    'source_score_inventories': [bind(SCORES_V2), bind(SCORES_RETRY)],
                    'source_witness_inventories': [bind(WITNESSES_V2), bind(WITNESSES_RETRY)],
                    'coordinate_inputs': bind(coord_in), 'bundle_inputs': bind(bundle_in),
                    'execution_inventory': bind(exec_inventory), 'execution_request': bind(exec_request),
                    'panel_count': len(PANELS)})
    print(json.dumps({'receipt': bind(receipt), 'outputs': [str(p) for p in
        (coord_in, bundle_in, exec_inventory, exec_request)]}, indent=2))


if __name__ == '__main__':
    main()
