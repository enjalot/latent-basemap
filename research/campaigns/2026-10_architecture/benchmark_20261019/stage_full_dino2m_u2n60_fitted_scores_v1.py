"""Stage the accepted Full-DINO 2M U2-n60 fitted-prefix public score panels.

This packet intentionally contains only the exact first 4096 fitted training
queries for the three registered reference populations. It reads saved
coordinates and audited metadata; it does not read source vectors or test values.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .score_job_specs import set_source_selectors
from .truth import array_sha256

R = Path('/data2/latent-basemap-research/benchmark-20261019')
DATASET = 'monet-dino-full'
METHOD = 'U2-n60'
ROWS = 2_000_000
DIMENSION = 2
MID = '11dfa12c08d4177c5c75600c45af7eb9b2774c024cae91e35373d0449fc390ca'
MANIFEST = R / 'datasets/monet-dino-full/roles-paired-assignment-rowwise-v3/manifest.json'
AUDIT = R / 'reports/dino-paired-rowwise-role-independent-audit-v1.json'
FIT = R / 'matrix-templates-v5/monet-dino-full-matrix-11dfa12c08d4/2m/U2-n60-ilp64-v1/receipt.json'
PROJECTION = FIT.parent / 'projection-only-public-v2/receipt.json'
FIT_REVIEW = R / 'reports/full-dino-rowwise2m-U2-n60-manager-fit-review-v1.json'
TRUTH = R / 'truth-2m-public-v2/monet-dino-full/fitted-prefix4096/monet-dino-full'
INPUT_ROOT = R / 'scores-rowwise-v3/inputs/monet-dino-full/U2-n60-fitted-v2/2m'
SCORE_ROOT = R / 'scores-rowwise-v3/monet-dino-full/2m/U2-n60-fitted-v2/fitted_train_prefix4096'
SCORE_SPECS = R / 'jobs/specs/monet-dino-full-rowwise2m-U2-n60-fitted-v2'
WITNESS_SPECS = R / 'jobs/specs/monet-dino-full-rowwise2m-U2-n60-fitted-v2-witnesses'
INVENTORY = R / 'reports/score-reviews/monet-dino-full-rowwise2m-U2-n60-fitted-score-inventory-v2.json'
WITNESS_INVENTORY = R / 'reports/score-reviews/monet-dino-full-rowwise2m-U2-n60-fitted-witness-inventory-v2.json'
STAGING = R / 'reports/score-reviews/monet-dino-full-rowwise2m-U2-n60-fitted-score-staging-v2.json'
PANELS = {
    'ref_train_2m': ['train_2m'],
    'ref_heldout_1000000': ['ref_heldout'],
    'train_union_proj_3x_2m': ['train_2m', 'proj_4m'],
}
TRUTH_SUFFIX = {
    'ref_train_2m': 'train_512k__ref-train-2m',
    'ref_heldout_1000000': 'train_512k__ref-heldout',
    'train_union_proj_3x_2m': 'train_512k__3x-train-2m',
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def dump(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def rolefile(manifest, key, role):
    path = Path(manifest[key][role])
    return (path if path.is_absolute() else MANIFEST.parent / path).resolve()


def main():
    all_bound = (MANIFEST, AUDIT, FIT, PROJECTION, FIT_REVIEW, TRUTH / 'density_truth_receipt.json')
    for path in all_bound:
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest, audit, fit, projection, review = [
        json.loads(path.read_text()) for path in (MANIFEST, AUDIT, FIT, PROJECTION, FIT_REVIEW)
    ]
    if sha(MANIFEST) != '70b240769d8206ac7627303bc37eea62165f0948fbb93d9b1acf2ce1e4b951aa':
        raise ValueError('Full-DINO audited role manifest bytes changed')
    if manifest.get('dataset_id') != DATASET or manifest.get('manifest_id') != MID:
        raise ValueError('Full-DINO dataset/manifest identity mismatch')
    if (audit.get('status') != 'passed' or audit.get('failures')
            or audit.get('manifest_id') != MID or audit.get('manifest_sha256') != sha(MANIFEST)):
        raise ValueError('Full-DINO independent role audit is not bound to current manifest')
    if (fit.get('status') != 'complete' or fit.get('method') != METHOD
            or fit.get('role_manifest_id') != MID or fit.get('role_manifest_sha256') != sha(MANIFEST)
            or int(fit.get('training_size', -1)) != ROWS):
        raise ValueError('Full-DINO accepted fit receipt mismatch')
    if (review.get('status') != 'passed' or review.get('failures')
            or review.get('method') != METHOD or review.get('training_size') != ROWS
            or review.get('fit_receipt', {}).get('sha256') != sha(FIT)):
        raise ValueError('Full-DINO fit review mismatch')
    if (projection.get('status') != 'complete' or projection.get('projection_only') is not True
            or projection.get('method') != METHOD or projection.get('fit_receipt_sha256') != sha(FIT)
            or projection.get('role_manifest_id') != MID or projection.get('dimension') != DIMENSION):
        raise ValueError('Full-DINO public projection receipt mismatch')
    truth_receipt = json.loads((TRUTH / 'density_truth_receipt.json').read_text())
    if (truth_receipt.get('identity_status') != 'verified' or truth_receipt.get('dataset_id') != DATASET
            or truth_receipt.get('manifest_id') != MID
            or truth_receipt.get('manifest_file_sha256') != sha(MANIFEST)
            or truth_receipt.get('query_role') != 'train_512k' or truth_receipt.get('metric') != 'cosine'):
        raise ValueError('Full-DINO fitted-prefix truth is incomplete or bound to another role manifest')
    for path in (INPUT_ROOT, SCORE_ROOT, SCORE_SPECS, WITNESS_SPECS, INVENTORY, WITNESS_INVENTORY, STAGING):
        if path.exists():
            raise FileExistsError(path)

    coords = {
        'train_2m': Path(fit['coordinates']['train']['path']).resolve(),
        'dev_queries': Path(projection['projection_roles']['dev_queries']['path']).resolve(),
        'ref_heldout': Path(projection['projection_roles']['ref_heldout']['path']).resolve(),
        'proj_4m': Path(projection['projection_roles']['projection']['path']).resolve(),
    }
    role_alias = {'train_2m': 'train', 'dev_queries': 'dev_queries',
                  'ref_heldout': 'ref_heldout', 'proj_4m': 'projection'}
    role_ids, selectors = {}, {}
    for role, coord_path in coords.items():
        record = (fit['coordinates']['train'] if role == 'train_2m'
                  else projection['projection_roles'][role_alias[role]])
        coords_array = np.load(coord_path, mmap_mode='r', allow_pickle=False)
        expected_rows = int(manifest['role_sizes'][role])
        if (coords_array.dtype != np.float32 or coords_array.shape != (expected_rows, DIMENSION)
                or not np.isfinite(coords_array).all() or sha(coord_path) != record['sha256']):
            raise ValueError(f'coordinate binding/shape/dtype mismatch for {role}')
        id_path = rolefile(manifest, 'role_id_arrays', role)
        selector_path = rolefile(manifest, 'role_arrays', role)
        if (sha(id_path) != manifest['role_id_sha256'][role]
                or sha(selector_path) != manifest['role_array_sha256'][role]):
            raise ValueError(f'audited selector/ID file changed for {role}')
        ids = np.load(id_path, mmap_mode='r', allow_pickle=False)
        selectors[role] = selector_path
        role_ids[role] = (id_path, ids)

    INPUT_ROOT.mkdir(parents=True)
    query_dir = INPUT_ROOT / 'queries'
    query_dir.mkdir()
    query_coord = np.asarray(np.load(coords['train_2m'], mmap_mode='r', allow_pickle=False)[:4096], dtype=np.float32)
    query_ids_path, query_ids_source = role_ids['train_2m']
    query_ids = np.asarray(query_ids_source[:4096], dtype=np.int64)
    qcoord_path, qid_path = query_dir / 'fitted_train_prefix4096.coordinates.f32.npy', query_dir / 'fitted_train_prefix4096.ids.i64.npy'
    np.save(qcoord_path, query_coord, allow_pickle=False)
    np.save(qid_path, query_ids, allow_pickle=False)
    query_binding = {
        'query_role': 'fitted_train_prefix4096', 'source_role': 'train_2m', 'prefix_rows': 4096, 'rows': len(query_ids),
        'coordinates': {'path': str(qcoord_path), 'sha256': sha(qcoord_path)},
        'ids': {'path': str(qid_path), 'sha256': sha(qid_path)},
        'source_coordinates': {'path': str(coords['train_2m']), 'sha256': sha(coords['train_2m'])},
        'source_ids': {'path': str(query_ids_path), 'sha256': manifest['role_id_sha256']['train_2m']},
        'selector': {'path': str(selectors['train_2m']), 'sha256': manifest['role_array_sha256']['train_2m']},
    }
    panel_bindings = {}
    for panel, roles in PANELS.items():
        panel_dir = INPUT_ROOT / panel
        panel_dir.mkdir()
        arrays, ids = [], []
        for role in roles:
            arrays.append(np.asarray(np.load(coords[role], mmap_mode='r', allow_pickle=False)))
            ids.append(np.asarray(role_ids[role][1], dtype=np.int64))
        refcoords = np.concatenate(arrays).astype(np.float32, copy=False)
        refids = np.concatenate(ids)
        if len(refids) != len(np.unique(refids)):
            raise ValueError(f'duplicate IDs in registered reference panel {panel}')
        cp, ip = panel_dir / 'reference.coordinates.f32.npy', panel_dir / 'reference.ids.i64.npy'
        np.save(cp, refcoords, allow_pickle=False)
        np.save(ip, refids, allow_pickle=False)
        panel_bindings[panel] = {
            'source_roles': roles, 'rows': len(refids),
            'coordinates': {'path': str(cp), 'sha256': sha(cp)},
            'ids': {'path': str(ip), 'sha256': sha(ip)},
        }

    input_receipt = {
        'schema': 'benchmark-monet-dino-full-public-score-inputs-v1', 'status': 'complete',
        'dataset_id': DATASET, 'method': METHOD, 'training_rows': ROWS, 'dimension': DIMENSION,
        'role_manifest': {'path': str(MANIFEST), 'sha256': sha(MANIFEST), 'manifest_id': MID},
        'role_audit': {'path': str(AUDIT), 'sha256': sha(AUDIT)},
        'fit_receipt': {'path': str(FIT), 'sha256': sha(FIT)},
        'fit_review': {'path': str(FIT_REVIEW), 'sha256': sha(FIT_REVIEW)},
        'projection_receipt': {'path': str(PROJECTION), 'sha256': sha(PROJECTION)},
        'truth_receipt': {'path': str(TRUTH / 'density_truth_receipt.json'), 'sha256': sha(TRUTH / 'density_truth_receipt.json')},
        'truth_metric': truth_receipt['metric'],
        'source_metric_declaration': truth_receipt['source_metric_declaration'],
        'query': query_binding, 'panels': panel_bindings,
        'query_roles_complete': ['fitted_train_prefix4096'], 'query_roles_pending': [],
        'test_values_opened': False,
    }
    input_path = INPUT_ROOT / 'input-derivation-receipt.json'
    dump(input_path, input_receipt)

    score_template_root = R / 'jobs/specs/jina-multilingual-rowwise2m-U2-n60-public-v5'
    witness_template_root = R / 'jobs/specs/minilm-wikipedia-en-rowwise2m-N2-witnesses-v1'
    score_entries, witness_entries = [], []
    for panel in PANELS:
        truth_dir = TRUTH / TRUTH_SUFFIX[panel]
        truth_meta = truth_dir / 'truth.json'
        if not truth_meta.is_file():
            raise FileNotFoundError(truth_meta)
        template_path = score_template_root / f'jina-multilingual-rowwise2m-U2-n60-fitted_train_prefix4096-{panel}-score-v5.job.json'
        template = json.loads(template_path.read_text())
        job_id = f'monet-dino-full-rowwise2m-U2-n60-fitted_train_prefix4096-{panel}-score-fitted-v1'
        output_dir = SCORE_ROOT / panel
        summary = output_dir / 'summary.json'
        argv = list(template['argv'])
        ref = panel_bindings[panel]
        replacements = {
            '--query-map': query_binding['coordinates']['path'],
            '--reference-map': ref['coordinates']['path'],
            '--query-ids': query_binding['ids']['path'],
            '--reference-ids': ref['ids']['path'],
            '--truth-dir': str(truth_dir), '--out': str(output_dir),
            '--query-identity': array_sha256(query_ids),
            '--reference-identity': array_sha256(np.load(ref['ids']['path'], allow_pickle=False)),
            '--role-manifest': str(MANIFEST),
        }
        for flag, value in replacements.items():
            argv[argv.index(flag) + 1] = value
        config = json.loads(argv[argv.index('--config') + 1])
        config.update({
            'dataset_id': DATASET, 'method': METHOD, 'dimension': DIMENSION,
            'query_role': 'fitted_train_prefix4096', 'query_prefix_rows': 4096, 'reference_panel': panel,
            'fit_receipt': str(FIT), 'fit_receipt_sha256': sha(FIT),
            'fit_complete_receipt': str(FIT), 'fit_complete_receipt_sha256': sha(FIT),
            'fit_review_receipt': str(FIT_REVIEW), 'fit_review_sha256': sha(FIT_REVIEW),
            'projection_receipt': str(PROJECTION), 'projection_receipt_sha256': sha(PROJECTION),
            'coordinate_sha256': {'query': query_binding['coordinates']['sha256'],
                                  'reference': ref['coordinates']['sha256'],
                                  'train': sha(coords['train_2m'])},
            'role_manifest_id': MID, 'role_manifest_sha256': sha(MANIFEST),
            'training_rows': ROWS,
            'truth_receipt_sha256': sha(TRUTH / 'density_truth_receipt.json'),
            'truth_pair_receipt_sha256': sha(TRUTH / 'density_truth_receipt.json'),
            'truth_metadata_sha256': sha(truth_meta),
        })
        argv[argv.index('--config') + 1] = json.dumps(config, sort_keys=True, separators=(',', ':'))
        argv[argv.index('--code-id') + 1] = 'rowwise-v3-monet-dino-full-U2-n60-fitted-metrics-v1'
        argv = set_source_selectors(argv, panel=panel, query_role='fitted_train_prefix4096', query_prefix_rows=4096)
        spec = copy.deepcopy(template)
        spec.update({'id': job_id, 'argv': argv, 'expected_outputs': [str(summary)]})
        spec_path = SCORE_SPECS / f'{job_id}.job.json'
        dump(spec_path, spec)
        score_entries.append({
            'dataset_id': DATASET, 'id': job_id, 'spec_path': str(spec_path),
            'spec_sha256': sha(spec_path), 'output': str(summary),
            'query_role': 'fitted_train_prefix4096', 'reference_panel': panel,
            'truth_manifest_sha256': sha(truth_meta),
        })

        witness_template_path = witness_template_root / f'minilm-wikipedia-en-rowwise2m-N2-fitted_train_prefix4096-{panel}-scalar-witness-v1.job.json'
        witness_template = json.loads(witness_template_path.read_text())
        witness_id = f'monet-dino-full-rowwise2m-U2-n60-fitted_train_prefix4096-{panel}-scalar-witness-v1'
        witness_output = R / f'reports/score-reviews/monet-dino-full-rowwise2m-U2-n60-fitted-witnesses-v1/{panel}.json'
        witness_argv = list(witness_template['argv'])
        for flag, value in {
            '--summary': str(summary), '--query-map': query_binding['coordinates']['path'],
            '--reference-map': ref['coordinates']['path'], '--query-ids': query_binding['ids']['path'],
            '--reference-ids': ref['ids']['path'], '--truth-dir': str(truth_dir), '--out': str(witness_output),
        }.items():
            witness_argv[witness_argv.index(flag) + 1] = value
        witness_spec = copy.deepcopy(witness_template)
        witness_spec.update({'id': witness_id, 'argv': witness_argv, 'expected_outputs': [str(witness_output)]})
        witness_spec_path = WITNESS_SPECS / f'{witness_id}.job.json'
        dump(witness_spec_path, witness_spec)
        witness_entries.append({
            'id': witness_id, 'spec_path': str(witness_spec_path), 'spec_sha256': sha(witness_spec_path),
            'output': str(witness_output), 'query_role': 'fitted_train_prefix4096', 'reference_panel': panel,
            'score_job_id': job_id, 'score_summary': str(summary),
        })

    dump(INVENTORY, {
        'schema': 'benchmark-public-score-job-inventory-v1', 'status': 'staged_pending_manager_admission',
        'dataset_id': DATASET, 'method': METHOD, 'training_rows': ROWS,
        'query_roles_complete': ['fitted_train_prefix4096'], 'query_roles_pending': [],
        'role_manifest': input_receipt['role_manifest'], 'role_audit': input_receipt['role_audit'],
        'fit_receipt': input_receipt['fit_receipt'], 'fit_review': input_receipt['fit_review'],
        'projection_receipt': input_receipt['projection_receipt'],
        'truth_receipt': input_receipt['truth_receipt'],
        'input_receipt': {'path': str(input_path), 'sha256': sha(input_path)},
        'entries': score_entries,
    })
    dump(WITNESS_INVENTORY, {
        'schema': 'benchmark-scalar-witness-inventory-v1', 'status': 'staged_pending_score_admission',
        'dataset_id': DATASET, 'method': METHOD, 'training_rows': ROWS,
        'query_roles_complete': ['fitted_train_prefix4096'], 'query_roles_pending': [],
        'implementation': {'path': str(Path(__file__).with_name('exact_map_rank_witness.py')),
                           'sha256': sha(Path(__file__).with_name('exact_map_rank_witness.py'))},
        'entries': witness_entries,
    })
    dump(STAGING, {
        'schema': 'monet-dino-full-rowwise2m-U2-n60-dev-score-staging-v2',
        'status': 'staged-awaiting-manager-admission', 'input_receipt': {'path': str(input_path), 'sha256': sha(input_path)},
        'score_inventory': {'path': str(INVENTORY), 'sha256': sha(INVENTORY)},
        'witness_inventory': {'path': str(WITNESS_INVENTORY), 'sha256': sha(WITNESS_INVENTORY)},
        'panel_count': len(score_entries), 'query_roles_complete': ['fitted_train_prefix4096'],
        'query_roles_pending': [],
    })
    print(json.dumps({
        'input_receipt': str(input_path), 'input_sha256': sha(input_path),
        'score_inventory': str(INVENTORY), 'score_inventory_sha256': sha(INVENTORY),
        'witness_inventory': str(WITNESS_INVENTORY), 'witness_inventory_sha256': sha(WITNESS_INVENTORY),
        'staging_receipt': str(STAGING), 'staging_sha256': sha(STAGING),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
