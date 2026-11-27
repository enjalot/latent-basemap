"""Stage sealed UMAP score requests for accepted 2M fits.

This metadata builder binds the already accepted test inference, test truth,
fit/projection receipts, registered source selectors, and exact saved reference
coordinates. It does not read source vectors or calculate benchmark scores.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .truth import array_sha256

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path('/home/enjalot/code/latent-basemap')
PANELS = (
    ('ref_train_2m', 'ref-train-2m', ('train_2m',), 2_000_000),
    ('ref_heldout_1000000', 'ref-heldout', ('ref_heldout',), 0),
    ('train_union_proj_3x_2m', '3x-train-2m', ('train_2m', 'proj_4m'), 2_000_000),
)
DATASETS = {
    'minilm-wikipedia-en': {
        'manifest': 'datasets/minilm-wikipedia-en/roles-rowwise-partial-v1/manifest.json',
        'audit': 'reports/wiki-rowwise-partial-role-independent-audit-v1.json',
        'truth': 'truth-test-v3/minilm-wikipedia-en-2m-core/minilm-wikipedia-en/density_truth_receipt.json',
        'inference_root': 'test-inference-v7',
        'audit_sha256': '087256650af7f64b693f2b72620361f82b9be7e7f855ce8a4ef0e3e5f82c67ff',
        'audit_name': 'wiki-rowwise-partial-role-independent-audit-v1.json',
        'fit_reviews': {
            'U2-d': 'reports/wiki2m-ILP64-U2-d-manager-fit-review-v1.json',
            'U2-n60': 'reports/wiki2m-ILP64-U2-n60-manager-fit-review-v1.json',
        },
    },
    'jina-fineweb-en': {
        'manifest': 'datasets/jina-fineweb-en/roles-rowwise-v2/manifest.json',
        'audit': 'reports/fineweb-rowwise-role-independent-audit-v1.json',
        'truth': 'truth-test-v4/jina-fineweb-en-2m-core/jina-fineweb-en/density_truth_receipt.json',
        'inference_root': 'test-inference-v7',
        'audit_name': 'fineweb-rowwise-role-independent-audit-v1.json',
        'fit_reviews': {
            'U2-d': 'reports/fineweb-rowwise2m-U2-d-manager-fit-review-v1.json',
            'U2-n60': 'reports/fineweb-rowwise2m-U2-n60-manager-fit-review-v1.json',
        },
    },
    'monet-dino-pca768': {
        'manifest': 'datasets/monet-dino-pca768/roles-paired-cache-v3/manifest.json',
        'audit': 'reports/monet-dino-pca768-paired-role-derivative-manager-audit-v1.json',
        'truth': 'truth-test-v4/monet-dino-pca768-2m-core/monet-dino-pca768/density_truth_receipt.json',
        'inference_root': 'test-inference-v7',
        'audit_name': 'monet-dino-pca768-paired-role-derivative-manager-audit-v1.json',
        'fit_reviews': {
            'U2-d': 'reports/pca-rowwise2m-U2-d-manager-fit-review-v1.json',
            'U2-n60': 'reports/pca-rowwise2m-U2-n60-manager-fit-review-v1.json',
        },
    },
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bind(path: Path) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {'path': str(path), 'sha256': sha(path)}


def write_new(path: Path, value: dict) -> dict:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    return bind(path)


def role_file(manifest_path: Path, manifest: dict, role: str, ids: bool = False) -> Path:
    key = 'role_id_arrays' if ids else 'role_arrays'
    p = Path(manifest[key][role])
    return (p if p.is_absolute() else manifest_path.parent / p).resolve()


def set_arg(argv: list[str], flag: str, value: str) -> None:
    key = '--' + flag
    places = [i for i, x in enumerate(argv) if x == key]
    if len(places) != 1:
        raise ValueError(f'expected one {key}, got {len(places)}')
    argv[places[0] + 1] = value


def remove_args(argv: list[str], flag: str) -> None:
    key = '--' + flag
    while key in argv:
        i = argv.index(key)
        del argv[i:i + 2]


def build(dataset: str, method: str) -> dict:
    cfg = DATASETS[dataset]
    if method not in cfg['fit_reviews']:
        raise ValueError(f'{method} is not an accepted fit for {dataset}')
    mp = (ROOT / cfg['manifest']).resolve()
    ap = (ROOT / cfg['audit']).resolve()
    tp = (ROOT / cfg['truth']).resolve()
    if cfg.get('inference_receipt'):
        infp = (ROOT / cfg['inference_receipt']).resolve()
        ijp = (ROOT / cfg['inference_job']).resolve()
    elif dataset == 'monet-dino-pca768' and method == 'U2-n60':
        infp = (ROOT / 'test-inference-v9/monet-dino-pca768-rowwise2m-U2-n60/receipt.json').resolve()
        ijp = (ROOT / 'jobs/monet-dino-pca768-rowwise2m-U2-n60-test-inference-v2/receipt.json').resolve()
    else:
        infp = (ROOT / cfg['inference_root'] / f'{dataset}-rowwise2m-{method}-test-inference-v1' / 'receipt.json').resolve()
        if not infp.exists():
            infp = (ROOT / cfg['inference_root'] / f'{dataset}-rowwise2m-{method}' / 'receipt.json').resolve()
        ijp = (ROOT / 'jobs' / f'{dataset}-rowwise2m-{method}-test-inference-v1' / 'receipt.json').resolve()
    frp = (ROOT / cfg['fit_reviews'][method]).resolve()
    manifest, audit, truth_receipt, inference, fit_review = [
        json.loads(p.read_text()) for p in (mp, ap, tp, infp, frp)
    ]
    if manifest['dataset_id'] != dataset or audit['status'] != 'passed' or audit.get('failures'):
        raise ValueError('manifest/audit qualification mismatch')
    if cfg.get('audit_sha256') and sha(ap) != cfg['audit_sha256']:
        raise ValueError('role audit digest differs from frozen registration')
    if audit.get('manifest_sha256') != sha(mp):
        raise ValueError('role audit does not bind selected manifest')
    if fit_review['status'] != 'passed' or fit_review.get('failures'):
        raise ValueError('fit review is not accepted')
    if inference['status'] != 'complete' or inference['method'] != method or inference['training_rows'] != 2_000_000:
        raise ValueError('test inference is not complete for this 2M method')
    if inference['test_gate']['role_manifest_sha256'] != sha(mp):
        raise ValueError('inference gate is bound to another role manifest')
    if not ijp.is_file():
        raise FileNotFoundError(ijp)
    inference_job = json.loads(ijp.read_text())
    if inference_job['status'] != 'complete' or inference_job['returncode'] != 0:
        raise ValueError('test inference scheduler receipt is not complete')

    fit_receipt_path = Path(fit_review['fit_receipt']['path']).resolve()
    fit_receipt = json.loads(fit_receipt_path.read_text())
    projection_path = Path(inference['projection_qualification_receipt_path']).resolve()
    projection = json.loads(projection_path.read_text())
    if projection['status'] != 'complete' or projection.get('projection_only') is not True:
        raise ValueError('projection qualification receipt is not accepted')
    if projection['role_manifest_id'] != manifest['manifest_id'] or projection['method'] != method:
        raise ValueError('projection qualification receipt identity mismatch')
    if projection['fit_receipt_sha256'] != sha(fit_receipt_path):
        raise ValueError('projection qualification does not bind accepted fit receipt')
    if projection['insertion_batch_permutation_qualification'].get('passed') is not True:
        raise ValueError('projection insertion order qualification did not pass')

    test_ids_path = role_file(mp, manifest, 'test_queries', ids=True)
    test_selector_path = role_file(mp, manifest, 'test_queries')
    test_ids = np.asarray(np.load(test_ids_path, allow_pickle=False), dtype=np.int64)
    query_coordinates = Path(inference['inference_roles']['test_queries']['coordinates']['path']).resolve()
    qmap = np.load(query_coordinates, mmap_mode='r', allow_pickle=False)
    if inference['test_ids_sha256'] != bind(test_ids_path)['sha256'] or inference['test_selector_sha256'] != bind(test_selector_path)['sha256']:
        raise ValueError('test role selectors differ from accepted inference')
    if qmap.shape != (4096, int(inference['dimension'])) or qmap.dtype != np.float32 or not np.isfinite(qmap).all():
        raise ValueError('test query map is not finite FP32 [4096,2]')

    source = manifest['source']
    source_receipt = Path(source['vector_receipt_path']).resolve() if source.get('vector_receipt_path') else Path(manifest['source_store_identity']['verification_receipt_path']).resolve()
    pairs = {p['reference_role']: p for p in truth_receipt['pairs']}
    if set(pairs) != {p[1] for p in PANELS}:
        raise ValueError('test truth role aliases do not match registered panels')
    base_req_path = (ROOT / 'jobs/drafts/monet-dino-pca768-rowwise2m-U2-d-test-score-request-v3.json'
                     if dataset == 'monet-dino-pca768' else
                     ROOT / f'jobs/drafts/openalex-rowwise2m-{method}-test-score-request-v2.json')
    base_req = json.loads(base_req_path.read_text())
    template_path = base_req_path.parent / (base_req['spec_drafts'][0] + '.json')
    template = json.loads(template_path.read_text())
    code = copy.deepcopy(base_req['contexts'][0]['code'])

    contexts, draft_names, draft_bindings = [], [], []
    ref_inputs = []
    for panel, truth_role, roles, panel_size in PANELS:
        chunks, id_chunks = [], []
        for role in roles:
            if role == 'train_2m':
                record = inference['train_coordinates']
            else:
                outrole = 'ref_heldout' if role == 'ref_heldout' else 'projection'
                record = projection['projection_roles'][outrole]
            cpath = Path(record['path']).resolve()
            c = np.load(cpath, mmap_mode='r', allow_pickle=False)
            idpath = role_file(mp, manifest, role, ids=True)
            ids = np.asarray(np.load(idpath, mmap_mode='r', allow_pickle=False), dtype=np.int64)
            if c.shape != (len(ids), 2) or c.dtype != np.float32 or not np.isfinite(c).all():
                raise ValueError(f'bad saved coordinate role {role}')
            chunks.append(np.asarray(c))
            id_chunks.append(ids)
        ref_coords = np.concatenate(chunks, axis=0)
        ref_ids = np.concatenate(id_chunks)
        if len(np.unique(ref_ids)) != len(ref_ids):
            raise ValueError(f'registered reference IDs are not unique: {panel}')
        ref_dir = ROOT / 'scores-test-v2' / 'inputs' / dataset / method / '2m' / 'sealed-request-v5' / panel
        ref_dir.mkdir(parents=True, exist_ok=False)
        rc_path, ri_path = ref_dir / 'reference.coordinates.f32.npy', ref_dir / 'reference.ids.npy'
        np.save(rc_path, ref_coords, allow_pickle=False)
        np.save(ri_path, ref_ids, allow_pickle=False)
        # Bind the exact source coordinate/ID lineage in a small sidecar.
        ref_receipt = {
            'schema': 'sealed-umap-reference-panel-inputs-v2', 'dataset_id': dataset,
            'method': method, 'training_rows': 2_000_000, 'reference_panel': panel,
            'reference_roles': list(roles), 'source_coordinate_roles': [
                {'path': str(Path(inference['train_coordinates']['path']).resolve()), 'sha256': sha(Path(inference['train_coordinates']['path']).resolve())}
                if role == 'train_2m' else {
                    'path': str(Path(projection['projection_roles']['ref_heldout' if role == 'ref_heldout' else 'projection']['path']).resolve()),
                    'sha256': sha(Path(projection['projection_roles']['ref_heldout' if role == 'ref_heldout' else 'projection']['path']).resolve())}
                for role in roles],
            'reference_coordinates': bind(rc_path), 'reference_ids': bind(ri_path),
            'role_manifest': bind(mp), 'role_audit': bind(ap), 'ordered_id_sha256': array_sha256(ref_ids),
        }
        receipt_path = ref_dir / 'reference-panel-inputs.receipt.json'
        write_new(receipt_path, ref_receipt)
        ref_inputs.append(bind(receipt_path))

        truth_dir = Path(pairs[truth_role]['truth_dir']).resolve()
        draft = copy.deepcopy(template)
        argv = draft['argv'].copy()
        config = json.loads(argv[argv.index('--config') + 1])
        fit_bind = bind(fit_receipt_path)
        fit_review_bind = bind(frp)
        projection_bind = bind(projection_path)
        inference_bind = bind(infp)
        truth_bind = bind(tp)
        source_search = Path(inference['source_search_receipt_path']).resolve()
        config.update({
            'dataset_id': dataset, 'method': method, 'training_rows': 2_000_000,
            'query_role': 'test_queries', 'reference_panel': panel,
            'role_manifest_id': manifest['manifest_id'], 'fit_receipt': str(fit_receipt_path),
            'fit_receipt_sha256': fit_bind['sha256'], 'fit_complete_receipt': str(fit_receipt_path),
            'fit_complete_receipt_sha256': fit_bind['sha256'], 'fit_review_receipt': str(frp),
            'fit_review_sha256': fit_review_bind['sha256'], 'projection_receipt': str(projection_path),
            'projection_receipt_sha256': projection_bind['sha256'],
            'coordinate_sha256': {'query': bind(query_coordinates)['sha256'], 'reference': bind(rc_path)['sha256'],
                                  'train': bind(Path(inference['train_coordinates']['path']))['sha256']},
            'truth_pair_receipt': str(tp), 'truth_pair_receipt_sha256': truth_bind['sha256'],
            'truth_receipt_sha256': truth_bind['sha256'], 'truth_metadata_sha256': bind(truth_dir / 'truth.json')['sha256'],
        })
        for flag, val in (
            ('query-map', str(query_coordinates)), ('reference-map', str(rc_path)),
            ('query-ids', str(test_ids_path)), ('reference-ids', str(ri_path)),
            ('truth-dir', str(truth_dir)), ('query-identity', array_sha256(test_ids)),
            ('reference-identity', array_sha256(ref_ids)), ('code-id', f'{dataset}-rowwise2m-{method}-test-v1'),
            ('config', json.dumps(config, sort_keys=True, separators=(',', ':'))),
            ('role-manifest', str(mp)), ('coordinate-receipt', str(infp)),
            ('test-gate-grant', f'{dataset}-rowwise2m-{method}-test-{panel}'),
            ('test-gate-path', 'PENDING_ROOT_GATE'), ('test-gate-sha256', 'PENDING_ROOT_GATE_SHA'),
            ('query-source-role', 'test_queries'),
        ):
            set_arg(argv, flag, str(val))
        remove_args(argv, 'reference-source-role')
        source_metric_index = argv.index('--source-metric')
        argv[source_metric_index:source_metric_index] = sum((['--reference-source-role', r] for r in roles), [])
        out = ROOT / 'scores-test-v2' / dataset / '2m' / method / 'test-request-v4' / panel
        if out.exists():
            raise FileExistsError(out)
        set_arg(argv, 'out', str(out))
        draft_id = f'{dataset}-rowwise2m-{method}-test-{panel}-draft-v5'
        draft.update({'id': draft_id, 'argv': argv, 'dataset': dataset, 'method': method,
                      'context': {'method': method, 'reference_panel': panel, 'training_size': panel_size},
                      'scheduler_template': {'threads': 1, 'memory_gib': 2, 'disk_gib': 0.25,
                                             'seconds': 1800, 'gpu': False,
                                             'expected_output': str(out / 'summary.json')}})
        draft_path = ROOT / 'jobs/drafts' / f'{draft_id}.json'
        draft_bind = write_new(draft_path, draft)
        draft_names.append(draft_id)
        draft_bindings.append(draft_bind)
        reference_bind = bind(rc_path)
        ids_bind = bind(ri_path)
        selector_test = bind(test_selector_path)
        artifacts = {
            'coordinate_receipt': inference_bind, 'query_coordinates': bind(query_coordinates),
            'query_ids': bind(test_ids_path), 'reference_coordinates': reference_bind,
            'reference_ids': ids_bind, 'source_ids_test_queries': bind(test_ids_path),
            'source_selector_test_queries': selector_test,
            'source_verification_receipt': bind(source_receipt),
        }
        for role in roles:
            artifacts[f'source_ids_{role}'] = bind(role_file(mp, manifest, role, ids=True))
            artifacts[f'source_selector_{role}'] = bind(role_file(mp, manifest, role))
        for key, filename in (
            ('truth_manifest', 'truth.json'), ('truth_offsets', 'offsets.i64.npy'),
            ('truth_ids', 'ids.i64.npy'), ('truth_weights', 'weights.f64.npy'),
            ('truth_eligible_counts', 'eligible-counts.i64.npy'), ('truth_source_cutoff', 'source-cutoff.f32.npy'),
        ):
            artifacts[key] = bind(truth_dir / filename)
        contexts.append({'artifacts': artifacts, 'code': copy.deepcopy(code),
                         'context': {'method': method, 'reference_panel': panel, 'training_size': panel_size},
                         'dataset': dataset, 'grant_id': f'{dataset}-rowwise2m-{method}-test-{panel}',
                         'purpose': 'score'})

    request = copy.deepcopy(base_req)
    request.update({
        'dataset': dataset, 'method': method, 'training_rows': 2_000_000,
        'role_manifest': bind(mp), 'role_audit': bind(ap), 'fit_receipt': bind(fit_receipt_path),
        'fit_review': bind(frp), 'projection_receipt': bind(projection_path),
        'inference_receipt': bind(infp), 'inference_job': bind(ijp),
        'truth_receipt': bind(tp), 'source_search_receipt': bind(Path(inference['source_search_receipt_path'])),
        'test_query_ids': bind(test_ids_path), 'test_query_selector': bind(test_selector_path),
        'contexts': contexts, 'spec_drafts': draft_names, 'status': 'draft-awaiting-root-review',
        'execution_authorized': False, 'request_version': 2,
        'selection_policy': f'All three registered test panels for the accepted 2M {method} fit; no test outcomes informed the recipe.',
        'root_action_requested': 'Review exact saved test coordinates, ordered source roles, truth panels, accepted fit/projection, and producer code before publishing score grants.',
    })
    request_path = ROOT / 'jobs/drafts' / f'{dataset}-rowwise2m-{method}-test-score-request-v5.json'
    request_bind = write_new(request_path, request)
    return {'dataset': dataset, 'method': method, 'request': request_bind,
            'drafts': draft_bindings, 'reference_input_receipts': ref_inputs,
            'inference': bind(infp), 'inference_job': bind(ijp), 'truth': bind(tp),
            'fit_review': bind(frp), 'role_manifest': bind(mp), 'role_audit': bind(ap)}


# Explicit 2M reopened-cell bindings; no inference path is inferred from a
# neighboring method or a guessed version suffix.
DATASETS['minilm-mix'] = {
    'manifest': 'datasets/minilm-mix/roles-v5/manifest.json',
    'audit': 'reports/minilm-mix-role-independent-audit-v5d.json',
    'truth': 'truth-test-v5/minilm-mix-2m-core/minilm-mix/density_truth_receipt.json',
    'inference_root': 'test-inference-v12',
    'fit_reviews': {
        'U2-n60': 'reports/minilm-mix-rowwise2m-U2-n60-manager-fit-review-v1.json',
    },
    'inference_receipt': 'test-inference-v12/minilm-mix-rowwise2m-U2-n60-v2/receipt.json',
    'inference_job': 'jobs/minilm-mix-rowwise2m-U2-n60-test-inference-v2/receipt.json',
}
DATASETS['monet-clip'] = {
    'manifest': 'datasets/monet-clip/roles-rowwise-v1/manifest-source-index-receipt-corrected-v2.json',
    'audit': 'reports/monet-clip-source-receipt-derivative-audit-v1.json',
    'truth': 'truth-test-v5/monet-clip-2m-core/monet-clip/density_truth_receipt.json',
    'inference_root': 'test-inference-v12',
    'fit_reviews': {
        'U2-d': 'reports/monet-clip-rowwise2m-U2-d-manager-fit-review-v1.json',
    },
    'inference_receipt': 'test-inference-v12/monet-clip-rowwise2m-U2-d-v3/receipt.json',
    'inference_job': 'jobs/monet-clip-rowwise2m-U2-d-test-inference-v3/receipt.json',
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=DATASETS, required=True)
    p.add_argument('--method', choices=('U2-d', 'U2-n60'), required=True)
    p.add_argument('--index', type=Path, required=True)
    a = p.parse_args()
    staged = build(a.dataset, a.method)
    write_new(a.index, {'schema': '2m-umap-sealed-score-request-index-v4',
                        'status': 'draft-awaiting-root-review', 'staged': staged})
    print(json.dumps(bind(a.index), indent=2))


if __name__ == '__main__':
    main()


# Fresh CLIP U2-n60 continuation: actual root-closed inference-v13 receipt.
DATASETS['monet-clip'] = {
    'manifest': 'datasets/monet-clip/roles-rowwise-v1/manifest-source-index-receipt-corrected-v2.json',
    'audit': 'reports/monet-clip-source-receipt-derivative-audit-v1.json',
    'truth': 'truth-test-v5/monet-clip-2m-core/monet-clip/density_truth_receipt.json',
    'inference_root': 'test-inference-v13',
    'fit_reviews': {
        'U2-n60': 'reports/monet-clip-rowwise2m-U2-n60-manager-fit-review-v1.json',
    },
    'inference_receipt': 'test-inference-v13/monet-clip-rowwise2m-U2-n60-v1/receipt.json',
    'inference_job': 'jobs/monet-clip-rowwise2m-U2-n60-test-inference-v1/receipt.json',
}
