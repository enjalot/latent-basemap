"""Stage three sealed review packets using the additive retry publication (v3)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
PUBLICATION = ROOT / 'test-gates/minilm-mix-rowwise2m-U2-n60-score-publication-continuation-v1/publication-union-retry-v2.json'
ORIGINAL_PUBLICATION = ROOT / 'test-gates/minilm-mix-rowwise2m-U2-n60-score-publication-continuation-v1/publication.json'
CONTINUATION = ROOT / 'reports/score-reviews/minilm-mix-2m-U2-n60-sealed-union-watchdog-continuation-admission-v1.json'
WITNESS_INVENTORY = ROOT / 'reports/score-reviews/minilm-mix-rowwise2m-U2-n60-sealed-witnesses-v4/inventory.json'
OUT = ROOT / 'reports/score-reviews/minilm-mix-rowwise2m-U2-n60-test-review-packets-v3'
WITNESS_SHA = '61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c'
PANELS = ('ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def bind(path: Path) -> dict:
    return {'path': str(path), 'sha256': sha(path)}


def put(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    publication = json.loads(PUBLICATION.read_text())
    original = json.loads(ORIGINAL_PUBLICATION.read_text())
    continuation = json.loads(CONTINUATION.read_text())
    inv = json.loads(WITNESS_INVENTORY.read_text())
    if (publication.get('schema') != 'manager-score-publication-additive-continuation-v1' or
            publication.get('status') != 'published' or publication.get('test_scores_computed') is not False):
        raise ValueError('Expected the root-published additive continuation')
    if publication.get('original_publication') != bind(ORIGINAL_PUBLICATION):
        raise ValueError('Additive publication does not bind the original publication bytes')
    if (continuation.get('schema') != 'manager-sealed-score-watchdog-continuation-v1' or
            continuation.get('status') != 'passed' or continuation.get('failures') or
            publication.get('continuation_admission') != bind(CONTINUATION)):
        raise ValueError('Additive publication lacks the exact passed retry admission')
    if (inv.get('schema') != 'minilm-mix-rowwise2m-U2-n60-sealed-scalar-witness-inventory-v4' or
            inv.get('status') != 'staged-and-guarded' or inv.get('dataset_id') != 'minilm-mix' or
            inv.get('method') != 'U2-n60' or inv.get('training_rows') != 2_000_000 or
            inv.get('publication') != bind(ORIGINAL_PUBLICATION)):
        raise ValueError('Unexpected witness inventory or original publication binding')
    if inv.get('witness_implementation', {}).get('sha256') != WITNESS_SHA:
        raise ValueError('Witness implementation hash mismatch')
    witness_impl = Path(inv['witness_implementation']['path'])
    if sha(witness_impl) != WITNESS_SHA:
        raise ValueError('Current witness implementation changed')
    w_by_panel = {e['reference_panel']: e for e in inv.get('entries', [])}
    if len(w_by_panel) != 3 or set(w_by_panel) != set(PANELS):
        raise ValueError('Witness inventory does not contain exactly the registered three panels')

    published_specs = {(x['path'], x['sha256']) for x in publication.get('jobs', [])}
    original_jobset = {(x['path'], x['sha256']) for x in original.get('jobs', [])}
    if not original_jobset.issubset(published_specs):
        raise ValueError('Additive publication dropped an original published job')
    retry_binding = publication.get('retry_execution', {}).get('spec', {})
    retry_jobs = [x for x in publication.get('jobs', []) if x.get('sha256') == retry_binding.get('sha256')]
    if len(retry_jobs) != 1:
        raise ValueError('Retry spec SHA is not unique in the additive publication job set')
    retry_pub_path = Path(retry_jobs[0]['path'])
    retry_binding_path = Path(retry_binding['path'])
    continuation_retry = continuation.get('published_retry_spec', {})
    if (continuation_retry.get('sha256') != retry_binding.get('sha256') or
            sha(retry_pub_path) != retry_binding.get('sha256') or
            sha(retry_binding_path) != retry_binding.get('sha256') or
            json.loads(retry_pub_path.read_text()) != json.loads(retry_binding_path.read_text())):
        raise ValueError('Additive publication retry spec bytes differ from continuation admission')

    OUT.mkdir(parents=True)
    bundle_out, bundle_in = OUT / 'bundle-review.json', OUT / 'bundle-review.inputs.json'
    exec_inventory, exec_request = OUT / 'execution-inventory.json', OUT / 'execution-request.json'
    bundle_panels, executions = [], []
    for panel in PANELS:
        entry = w_by_panel[panel]
        score_binding = entry['score_spec']
        score_spec_path = Path(score_binding['path'])
        score_spec = json.loads(score_spec_path.read_text())
        if (sha(score_spec_path) != score_binding['sha256'] or
                (str(score_spec_path), score_binding['sha256']) not in published_specs or
                score_spec.get('id') != score_binding['id']):
            raise ValueError(f'Score spec is not exactly bound by additive publication: {panel}')
        score_flags = score_spec['argv']
        cfg = json.loads(score_flags[score_flags.index('--config') + 1])
        if (cfg.get('dataset_id'), cfg.get('method'), cfg.get('training_rows'), cfg.get('query_role'),
                cfg.get('reference_panel')) != ('minilm-mix', 'U2-n60', 2_000_000, 'test_queries', panel):
            raise ValueError(f'Score config identity mismatch for {panel}')
        summary = Path(entry['score_summary']['path'])
        if (score_spec.get('expected_outputs') != [str(summary)] or not summary.is_file() or
                sha(summary) != entry['score_summary']['sha256']):
            raise ValueError(f'Score summary binding mismatch for {panel}')
        score_receipt = Path(entry['score_receipt']['path'])
        witness_spec_path = Path(entry['witness_spec']['path'])
        witness_output = Path(entry['witness_output'])
        witness_id = entry['witness_spec']['id']
        witness_receipt = ROOT / 'jobs' / witness_id / 'receipt.json'
        if not all(p.is_file() for p in (score_receipt, witness_spec_path, witness_output, witness_receipt)):
            raise FileNotFoundError(f'Incomplete score/witness artifacts for {panel}')
        if sha(score_receipt) != entry['score_receipt']['sha256']:
            raise ValueError(f'Score receipt changed after inventory for {panel}')
        sr = json.loads(score_receipt.read_text())
        ws = json.loads(witness_spec_path.read_text())
        wr = json.loads(witness_receipt.read_text())
        if (sr.get('id') != score_spec['id'] or sr.get('status') != 'complete' or sr.get('returncode') != 0 or
                sr.get('spec_sha256') != canonical_sha(score_spec) or str(summary) not in sr.get('expected_outputs', [])):
            raise ValueError(f'Successful score scheduler receipt mismatch for {panel}')
        if (ws.get('id') != witness_id or sha(witness_spec_path) != entry['witness_spec']['sha256'] or
                ws.get('expected_outputs') != [str(witness_output)]):
            raise ValueError(f'Witness spec binding mismatch for {panel}')
        if (wr.get('id') != witness_id or wr.get('status') != 'complete' or wr.get('returncode') != 0 or
                wr.get('spec_sha256') != canonical_sha(ws) or str(witness_output) not in wr.get('expected_outputs', [])):
            raise ValueError(f'Successful witness scheduler receipt mismatch for {panel}')
        witness = json.loads(witness_output.read_text())
        summary_doc = json.loads(summary.read_text())
        if witness.get('status') != 'passed' or witness.get('implementation', {}).get('sha256') != WITNESS_SHA:
            raise ValueError(f'Witness did not pass exact implementation for {panel}')
        if witness.get('comparison_identity') != summary_doc.get('comparison_identity'):
            raise ValueError(f'Witness comparison identity mismatch for {panel}')
        bundle_panels.append({'summary': bind(summary), 'witness': bind(witness_output),
                              'arithmetic_output': str(OUT / f'{panel}-arithmetic.json')})
        executions.append({
            'query_role': 'test_queries', 'reference_panel': panel,
            'score': {'id': score_spec['id'], 'spec_path': str(score_spec_path), 'spec_sha256': sha(score_spec_path),
                      'receipt_path': str(score_receipt), 'receipt_sha256': sha(score_receipt),
                      'summary_path': str(summary), 'summary_sha256': sha(summary)},
            'witness': {'id': witness_id, 'spec_path': str(witness_spec_path), 'spec_sha256': sha(witness_spec_path),
                        'receipt_path': str(witness_receipt), 'receipt_sha256': sha(witness_receipt),
                        'output_path': str(witness_output), 'output_sha256': sha(witness_output)},
        })
    put(bundle_in, {'campaign_root': str(ROOT), 'output': str(bundle_out),
                    'reviewed_witness_implementation_sha256': [WITNESS_SHA], 'panels': bundle_panels})
    put(exec_inventory, {'schema': 'manager-score-execution-inventory-v1', 'status': 'complete',
                         'dataset_id': 'minilm-mix', 'training_rows': 2_000_000, 'method': 'U2-n60',
                         'score_publication': bind(PUBLICATION), 'witness_inventory': bind(WITNESS_INVENTORY),
                         'entries': executions})
    put(exec_request, {'packets': [{'inventory': str(exec_inventory), 'score_publication': str(PUBLICATION),
                                    'reviews': {'U2-n60': {'arithmetic': str(bundle_out)}}}]})
    put(OUT / 'staging-receipt.json', {'schema': 'minilm-mix-rowwise2m-U2-n60-test-review-packet-v3',
                                      'status': 'complete_pending_review', 'publication': bind(PUBLICATION),
                                      'continuation_admission': bind(CONTINUATION),
                                      'witness_inventory': bind(WITNESS_INVENTORY), 'panels': list(PANELS),
                                      'bundle_inputs': bind(bundle_in), 'execution_inventory': bind(exec_inventory),
                                      'execution_request': bind(exec_request)})
    print(json.dumps({'status': 'staged', 'panels': len(executions), 'bundle_inputs': bind(bundle_in),
                      'execution_inventory': bind(exec_inventory), 'execution_request': bind(exec_request)}, indent=2))


if __name__ == '__main__':
    main()
