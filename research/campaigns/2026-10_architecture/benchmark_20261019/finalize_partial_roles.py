"""Finalize an exact-role partial manifest from a fail-closed capacity receipt.

This operation writes no new role selectors and does not rerun role selection.
It binds the original spec, failure receipt, exact completed selectors and
identity-component sidecars for reporting queries. Embedding values remain
unopened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .data_rowwise import _verify_bindings, identity_components, sha256_file
from .schema import ROLE_COUNTS


def _load_array(path: str | Path):
    return np.load(path, mmap_mode='r', allow_pickle=False)


def _protected_rows(spec: dict) -> np.ndarray:
    paths = [spec['protected_rows_path'], *spec.get('additional_protected_rows_paths', [])]
    arrays = []
    for path in paths:
        if str(path).endswith('.bin'):
            arrays.append(np.fromfile(path, dtype='<u8').astype(np.int64, copy=False))
        else:
            arrays.append(_load_array(path).astype(np.int64, copy=False))
    return arrays[0] if len(arrays) == 1 else np.concatenate(arrays)


def _eligible_order(spec: dict, ids: np.ndarray, candidate_rows: np.ndarray,
                    families: dict[str, np.ndarray], digests: np.ndarray,
                    components: np.ndarray) -> np.ndarray:
    protected = _protected_rows(spec)
    protected_components = np.unique(components[protected])
    for name, path in spec.get('protected_family_key_arrays', {}).items():
        keys = _load_array(path)
        if keys.dtype != families[name].dtype:
            raise ValueError(f'external protected family dtype mismatch: {name}')
        if keys.dtype.kind == 'V':
            keys = keys[keys != np.void(bytes(keys.dtype.itemsize))]
        matched = np.isin(families[name], keys)
        protected_components = np.union1d(protected_components,
                                           np.unique(components[matched]))
    vector_paths = spec.get('protected_vector_digests_paths', [])
    if not vector_paths and spec.get('protected_vector_digests_path'):
        vector_paths = [spec['protected_vector_digests_path']]
    for path in vector_paths:
        keys = _load_array(path)
        if keys.dtype != digests.dtype:
            raise ValueError('external protected vector digest dtype mismatch')
        if keys.dtype.kind == 'V':
            keys = keys[keys != np.void(bytes(keys.dtype.itemsize))]
        matched = np.isin(digests, keys)
        protected_components = np.union1d(protected_components,
                                           np.unique(components[matched]))
    eligible = candidate_rows[~np.isin(components[candidate_rows], protected_components)]
    rng = np.random.default_rng(int(spec['seed']))
    return eligible[rng.permutation(len(eligible))]


def validate_partial_manifest(manifest: dict) -> None:
    """Validate exact counts for every included role and explicit omissions."""
    if manifest.get('schema') != 'latent-basemap-benchmark-partial-roles-v1':
        raise ValueError('unsupported partial role manifest schema')
    roles = manifest.get('role_sizes', {})
    if set(roles) != set(manifest.get('role_arrays', {})):
        raise ValueError('partial role sizes and selector names differ')
    if set(roles) != set(manifest.get('role_id_arrays', {})):
        raise ValueError('partial role sizes and stable-ID names differ')
    if set(roles) != set(manifest.get('role_array_sha256', {})):
        raise ValueError('partial role sizes and selector hashes differ')
    if set(roles) != set(manifest.get('role_id_sha256', {})):
        raise ValueError('partial role sizes and stable-ID hashes differ')
    for name, count in roles.items():
        if name not in ROLE_COUNTS or count != ROLE_COUNTS[name]:
            raise ValueError(f'included partial role is not exact at registered size: {name}')
    missing = sorted(set(ROLE_COUNTS) - set(roles))
    if missing != sorted(manifest.get('missing_roles', [])):
        raise ValueError('partial missing-role list is not the complement of included roles')
    if manifest.get('partial_status') != 'verified_partial_exact_roles':
        raise ValueError('partial manifest status is not verified')
    if manifest.get('identity_status') not in ('verified', 'verified_smoke'):
        raise ValueError('partial manifest identity evidence is not verified')
    if manifest.get('selection_receipt', {}).get('no_partial_selector_counted_as_complete') is not True:
        raise ValueError('partial manifest must mark omitted short selectors as incomplete')


def finalize(spec_path: Path, failure_receipt_path: Path, output_dir: Path,
             *, unavailable_training_sizes: list[int] | None = None,
             missing_roles: list[str] | None = None) -> dict:
    spec_path = spec_path.resolve()
    failure_receipt_path = failure_receipt_path.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    spec = json.loads(spec_path.read_text())
    failure_path = json.loads(failure_receipt_path.read_text())
    if failure_path.get('schema') != 'latent-basemap-role-allocation-failure-v1':
        raise ValueError('input is not a rowwise allocation failure receipt')
    if failure_path.get('status') != 'infeasible_exact_role_capacity':
        raise ValueError('failure receipt does not record exact role capacity exhaustion')
    if failure_path.get('dataset_id') != spec.get('dataset_id'):
        raise ValueError('failure receipt and role spec dataset IDs differ')
    if failure_path.get('source_manifest') != spec.get('source'):
        raise ValueError('failure receipt source metadata differs from the role spec')
    if failure_path.get('algorithm_sha256', {}).get('data_rowwise_py') != sha256_file(
            Path(__file__).with_name('data_rowwise.py')):
        raise ValueError('failure receipt was generated by a different data_rowwise entrypoint')
    if failure_path.get('algorithm_sha256', {}).get('rowwise_allocator_py') != sha256_file(
            Path(__file__).with_name('rowwise_allocator.py')):
        raise ValueError('failure receipt was generated by a different rowwise allocator')
    _verify_bindings(spec['identity_audit'])

    all_paths = spec['identity_array_paths']
    ids = _load_array(all_paths['row_ids'])
    digests = _load_array(all_paths['vector_digests'])
    families = {name: _load_array(all_paths[key])
                for name, key in spec['family_key_arrays'].items()}
    if (ids.ndim != 1 or digests.shape != ids.shape or
            any(values.shape != ids.shape for values in families.values())):
        raise ValueError('source identity sidecars are not aligned')
    candidate_rows = _load_array(spec['candidate_rows_path']).astype(np.int64, copy=False)
    components = identity_components(ids, families, digests)
    order = _eligible_order(spec, ids, candidate_rows, families, digests, components)
    if len(order) != int(failure_path['candidate_permutation_count']):
        raise ValueError('reconstructed eligible row count differs from capacity receipt')
    priority_order_sha256 = hashlib.sha256(np.asarray(order, dtype='<i8').tobytes()).hexdigest()

    completed = failure_path.get('completed_exact_roles', {})
    required_missing = sorted(set(ROLE_COUNTS) - set(completed))
    declared_missing = sorted(missing_roles if missing_roles is not None else required_missing)
    if declared_missing != required_missing:
        raise ValueError(f'missing role declarations do not match failure receipt: {required_missing}')
    role_rows: dict[str, np.ndarray] = {}
    role_ids: dict[str, np.ndarray] = {}
    role_array_paths, role_array_hashes = {}, {}
    role_id_paths, role_id_hashes = {}, {}
    for name, record in completed.items():
        if name not in ROLE_COUNTS or int(record['exact_count']) != ROLE_COUNTS[name]:
            raise ValueError(f'completed role is not at its registered exact size: {name}')
        rows_path = Path(record['rows_path']).resolve()
        ids_path = Path(record['stable_ids_path']).resolve()
        if sha256_file(rows_path) != record['rows_sha256']:
            raise ValueError(f'completed role selector changed: {name}')
        if sha256_file(ids_path) != record['stable_ids_sha256']:
            raise ValueError(f'completed role stable IDs changed: {name}')
        rows = _load_array(rows_path)
        stable_ids = _load_array(ids_path)
        if len(rows) != ROLE_COUNTS[name] or len(stable_ids) != ROLE_COUNTS[name]:
            raise ValueError(f'completed role array count changed: {name}')
        if not np.array_equal(stable_ids, ids[rows]):
            raise ValueError(f'completed role stable IDs differ from source rows: {name}')
        role_rows[name] = rows
        role_ids[name] = stable_ids
        role_array_paths[name] = str(rows_path)
        role_array_hashes[name] = record['rows_sha256']
        role_id_paths[name] = str(ids_path)
        role_id_hashes[name] = record['stable_ids_sha256']

    component_dir = output_dir / 'identity-components'
    component_dir.mkdir(parents=True, exist_ok=True)
    role_component_paths, role_component_hashes = {}, {}
    for name in ('dev_queries', 'test_queries'):
        if name not in role_rows:
            continue
        component_path = component_dir / f'{name}.u64.npy'
        np.save(component_path, components[role_rows[name]].astype('<u8', copy=False), allow_pickle=False)
        role_component_paths[name] = str(component_path.resolve())
        role_component_hashes[name] = sha256_file(component_path)

    source = spec['source']
    source_identity = source.get('source_store_identity')
    vector_identity = None
    if source_identity is None and source.get('vector_manifest_path'):
        vector_identity = {key: source[key] for key in (
            'vector_manifest_path', 'vector_manifest_sha256',
            'vector_receipt_path', 'vector_receipt_sha256')}
    failure_sha = sha256_file(failure_receipt_path)
    spec_sha = sha256_file(spec_path)
    available_training_roles = sorted(
        int(ROLE_COUNTS[name]) for name in ('train_512k', 'train_2m', 'train_4m')
        if name in role_rows)
    required_panels = {
        524_288: ('train_512k', 'proj_1m'),
        2_000_000: ('train_2m', 'proj_4m'),
        4_000_000: ('train_4m', 'proj_8m'),
    }
    available_benchmark_training_sizes = [
        size for size, required in required_panels.items()
        if all(role in role_rows for role in required)
    ]
    unavailable = sorted(set(int(x) for x in (unavailable_training_sizes or [])))
    manifest_payload = {
        'schema': 'latent-basemap-benchmark-partial-roles-v1',
        'dataset_id': spec['dataset_id'], 'source': source,
        'role_array_sha256': role_array_hashes,
        'role_id_sha256': role_id_hashes,
        'role_identity_component_sha256': role_component_hashes,
        'role_sizes': {name: int(len(rows)) for name, rows in role_rows.items()},
        'missing_roles': declared_missing,
        'seed': int(spec['seed']),
        'ordering_id': 'uniform-row-priority-component-ownership-v1',
        'failure_receipt_sha256': failure_sha, 'role_spec_sha256': spec_sha,
    }
    manifest_id = hashlib.sha256(json.dumps(
        manifest_payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    manifest = {
        'schema': manifest_payload['schema'], 'dataset_id': spec['dataset_id'],
        'manifest_id': manifest_id, 'identity_status': spec['identity_audit']['status'],
        'source': source, 'source_store_identity': source.get('source_store_identity'),
        'source_vector_identity': vector_identity,
        'role_sizes': manifest_payload['role_sizes'],
        'role_arrays': role_array_paths, 'role_array_sha256': role_array_hashes,
        'role_id_arrays': role_id_paths, 'role_id_sha256': role_id_hashes,
        'role_identity_component_arrays': role_component_paths,
        'role_identity_component_sha256': role_component_hashes,
        'role_array_dtype': 'int64 source embedding-store row indices',
        'role_id_array_dtype': str(ids.dtype),
        'identity_audit': spec['identity_audit'],
        'role_policy': {
            'seed': int(spec['seed']),
            'ordering_id': 'uniform-row-priority-component-ownership-v1',
            'ordering': 'one seeded NumPy PCG64 permutation of eligible rows; exact rows are accepted in priority order; each component is owned by the first primary role accepting one row; later roles skip other owners',
            'allocation_code_sha256': failure_path['algorithm_sha256']['data_rowwise_py'],
            'rowwise_allocator_code_sha256': failure_path['algorithm_sha256']['rowwise_allocator_py'],
            'test_embeddings_opened': False, 'test_results_opened': False,
        },
        'partial_status': 'verified_partial_exact_roles',
        'missing_roles': declared_missing,
        'unavailable_training_sizes': unavailable,
        'available_training_role_sizes': available_training_roles,
        'available_benchmark_training_sizes': available_benchmark_training_sizes,
        'unavailable_training_size_explanation': (
            'A complete three-panel benchmark cell is unavailable at this training size '
            'because the required projection8M role is absent; the exact train4M selector '
            'is present and remains available for other registered analyses.' if unavailable else None),
        'selection_receipt': {
            'candidate_row_count': int(failure_path['candidate_row_count']),
            'eligible_candidate_row_count': int(failure_path['eligible_candidate_row_count']),
            'candidate_order_sha256': priority_order_sha256,
            'permutation_cursor_final': int(failure_path['final_permutation_cursor']),
            'completed_exact_role_counts': manifest_payload['role_sizes'],
            'missing_roles': declared_missing,
            'failure_receipt': {'path': str(failure_receipt_path), 'sha256': failure_sha},
            'role_spec': {'path': str(spec_path), 'sha256': spec_sha},
            'attempted_role': failure_path['attempted_role'],
            'attempted_exact_increment': int(failure_path['attempted_exact_count']),
            'accepted_but_uncommitted_rows': int(failure_path['accepted_uncommitted_rows_omitted']),
            'requested_role_counts_all_exact': False,
            'every_included_role_count_exact': True,
            'no_partial_selector_counted_as_complete': True,
        },
    }
    out_path = output_dir / 'manifest.json'
    validate_partial_manifest(manifest)
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--failure-receipt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--unavailable-training-size', type=int, action='append', default=[])
    parser.add_argument('--missing-role', action='append', default=None)
    args = parser.parse_args()
    result = finalize(args.spec, args.failure_receipt, args.output,
                      unavailable_training_sizes=args.unavailable_training_size,
                      missing_roles=args.missing_role)
    print(json.dumps({'manifest_id': result['manifest_id'],
                      'role_sizes': result['role_sizes'],
                      'missing_roles': result['missing_roles']}, indent=2))


if __name__ == '__main__':
    main()
