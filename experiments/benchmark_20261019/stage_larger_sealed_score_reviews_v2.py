"""Stage review packets for completed larger sealed score triplets.

Version 2 fixes the v1 scheduler output-name mismatch by defining emitted and
declared paths in one function. It does not run score or witness numerics.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

R = Path('/data2/latent-basemap-research/benchmark-20261019')
SOURCE_INVENTORY = R/'reports/score-reviews/larger-sealed-scalar-witness-job-inventory-v2.json'
TARGETS = (
    ('openalex-denseon', 2_000_000, 'N2'),
    ('openalex-denseon', 2_000_000, 'U2-d'),
    ('openalex-denseon', 2_000_000, 'N3'),
    ('minilm-wikipedia-en', 2_000_000, 'N2'),
)
OUTDIR = R/'reports/score-reviews/larger-sealed-method-reviews-v2'


def output_paths() -> list[Path]:
    """The single source of truth for both scheduler outputs and emitted files."""
    paths: list[Path] = []
    for dataset, n, method in TARGETS:
        stem = f'{dataset}-{n}-{method}-test'
        paths.extend((OUTDIR/f'{stem}-bundle-review.inputs.json',
                      OUTDIR/f'{stem}-execution-inventory.json',
                      OUTDIR/f'{stem}-execution-request.json'))
    paths.append(OUTDIR/'staging-receipt.json')
    return paths


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bind(path: Path) -> dict:
    return {'path': str(path), 'sha256': sha(path)}


def dump(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main() -> None:
    expected = output_paths()
    if len(expected) != len(set(expected)):
        raise ValueError('declared outputs are not unique')
    if OUTDIR.exists():
        raise FileExistsError(OUTDIR)
    inv = json.loads(SOURCE_INVENTORY.read_text())
    if inv.get('schema') != 'benchmark-larger-sealed-scalar-witness-job-inventory-v2':
        raise ValueError('unexpected scalar witness inventory schema')
    if sha(Path(inv['runner']['path'])) != inv['runner']['sha256']:
        raise ValueError('witness inventory runner binding changed')
    OUTDIR.mkdir(parents=True)
    emitted: list[Path] = []
    emitted: list[Path] = []
    for dataset, n, method in TARGETS:
        entries = [e for e in inv['jobs'] if e['dataset_id'] == dataset
                   and int(e['training_rows']) == n and e['method'] == method]
        if len(entries) != 3:
            raise ValueError(f'{dataset}/{n}/{method}: expected 3 registered reference panels')
        expected_panels = {'ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m'}
        if {e['reference_panel'] for e in entries} != expected_panels:
            raise ValueError(f'{dataset}/{n}/{method}: reference-panel set is not the registered 2M set')
        stem = f'{dataset}-{n}-{method}-test'
        bundle_path = OUTDIR/f'{stem}-bundle-review.inputs.json'
        bundle_output = OUTDIR/f'{stem}-bundle-review.json'
        execution_inventory_path = OUTDIR/f'{stem}-execution-inventory.json'
        execution_request_path = OUTDIR/f'{stem}-execution-request.json'
        execution_output = OUTDIR/f'{stem}-execution-closure.json'
        panels = []
        executions = []
        publications = set()
        for e in sorted(entries, key=lambda x: x['reference_panel']):
            score_spec = Path(e['score_spec']['path'])
            witness_spec = Path(e['witness_spec']['path'])
            summary = Path(e['score_summary']['path'])
            witness_out = Path(e['witness_output'])
            score_rc = R/'jobs'/e['score_spec']['id']/'receipt.json'
            witness_rc = R/'jobs'/e['witness_spec']['id']/'receipt.json'
            for required in (score_spec, witness_spec, summary, witness_out, score_rc, witness_rc):
                if not required.is_file():
                    raise FileNotFoundError(f'{dataset}/{n}/{method}: expected completed artifact missing: {required}')
            ss = json.loads(score_spec.read_text())
            sr = json.loads(score_rc.read_text())
            ws = json.loads(witness_spec.read_text())
            wr = json.loads(witness_rc.read_text())
            if ss.get('id') != e['score_spec']['id'] or sha(score_spec) != e['score_spec']['sha256']:
                raise ValueError(f'{dataset}/{n}/{method}: score spec binding mismatch')
            if sr.get('status') != 'complete' or sr.get('returncode') != 0 or sr.get('id') != ss['id']:
                raise ValueError(f'{dataset}/{n}/{method}: score receipt is not successful')
            if str(summary) not in ss.get('expected_outputs', []) or str(summary) not in sr.get('expected_outputs', []):
                raise ValueError(f'{dataset}/{n}/{method}: summary not bound by score spec and receipt')
            if e['score_summary'].get('sha256') and sha(summary) != e['score_summary']['sha256']:
                raise ValueError(f'{dataset}/{n}/{method}: summary changed after witness inventory creation')
            if ws.get('id') != e['witness_spec']['id'] or sha(witness_spec) != e['witness_spec']['sha256']:
                raise ValueError(f'{dataset}/{n}/{method}: witness spec binding mismatch')
            if wr.get('status') != 'complete' or wr.get('returncode') != 0 or wr.get('id') != ws['id']:
                raise ValueError(f'{dataset}/{n}/{method}: witness receipt is not successful')
            if str(witness_out) not in wr.get('expected_outputs', []):
                raise ValueError(f'{dataset}/{n}/{method}: witness output not bound by its receipt')
            summary_binding, witness_binding = bind(summary), bind(witness_out)
            panels.append({'summary': summary_binding, 'witness': witness_binding,
                           'arithmetic_output': str(OUTDIR/f'{dataset}-{n}-{method}-{e["reference_panel"]}-arithmetic.json')})
            publications.add(e['score_publication']['path'])
            executions.append({
                'query_role': e['query_role'], 'reference_panel': e['reference_panel'],
                'score': {'id': ss['id'], 'receipt_path': str(score_rc), 'receipt_sha256': sha(score_rc),
                          'spec_path': str(score_spec), 'spec_sha256': sha(score_spec),
                          'summary_path': str(summary), 'summary_sha256': sha(summary)},
                'witness': {'id': ws['id'], 'output_path': str(witness_out), 'output_sha256': sha(witness_out),
                            'receipt_path': str(witness_rc), 'receipt_sha256': sha(witness_rc),
                            'spec_path': str(witness_spec), 'spec_sha256': sha(witness_spec)},
            })
        if len(publications) != 1:
            raise ValueError(f'{dataset}/{n}/{method}: panels do not share one published score gate')
        bundle = {'campaign_root': str(R), 'output': str(bundle_output),
                  'reviewed_witness_implementation_sha256': inv['witness_implementation']['sha256'],
                  'panels': panels}
        dump(bundle_path, bundle)
        execution_inventory = {'schema': 'benchmark-larger-sealed-method-execution-inventory-v1',
                               'status': 'complete', 'entries': executions}
        dump(execution_inventory_path, execution_inventory)
        publication = next(iter(publications))
        request = {'packets': [{'inventory': str(execution_inventory_path),
                                'score_publication': publication,
                                'reviews': {method: {'arithmetic': str(bundle_output)}}}]}
        dump(execution_request_path, request)
        emitted.extend((bundle_path, execution_inventory_path, execution_request_path))
    receipt_path = OUTDIR/'staging-receipt.json'
    dump(receipt_path, {'schema': 'larger-sealed-method-review-packet-staging-v2',
                        'status': 'complete_pending_manager_review',
                        'source_inventory': bind(SOURCE_INVENTORY),
                        'methods': [{'dataset_id': d, 'training_rows': n, 'method': m,
                                     'bundle_inputs': str(OUTDIR/f'{d}-{n}-{m}-test-bundle-review.inputs.json'),
                                     'execution_inventory': str(OUTDIR/f'{d}-{n}-{m}-test-execution-inventory.json'),
                                     'execution_request': str(OUTDIR/f'{d}-{n}-{m}-test-execution-request.json'),
                                     'score_publication': next(iter({e['score_publication']['path'] for e in inv['jobs'] if e['dataset_id'] == d and int(e['training_rows']) == n and e['method'] == m}))}
                                    for d, n, m in TARGETS]})
    emitted.append(receipt_path)
    if set(emitted) != set(expected):
        raise AssertionError(f'emitted/declared outputs differ: emitted={sorted(map(str, emitted))}; expected={sorted(map(str, expected))}')
    print(json.dumps({'status': 'complete', 'receipt': bind(receipt_path),
                      'expected_outputs_match': True, 'outputs': [str(p) for p in expected]}, sort_keys=True))


if __name__ == '__main__':
    main()
