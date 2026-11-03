"""Rebuild OpenAlex protected source-store rows from prior identity sidecars."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path('/data/openalex-denseon/20261012T073823Z')
HIERARCHY = Path('/data/latent-basemap/sandbox/hierarchy-20261018')
TRANSFER = Path('/data/latent-basemap/sandbox/hierarchy-transfer-20261018')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(temp, path)


def build(output: Path, *, root: Path = ROOT, hierarchy: Path = HIERARCHY) -> dict:
    pool = root / 'candidate-pool'
    source_path = pool / 'source_rows.u32.npy'
    source = np.load(source_path, mmap_mode='r', allow_pickle=False)
    if source.dtype != np.uint32 or source.ndim != 1:
        raise ValueError('candidate source row map must be uint32 vector')
    n = len(source)
    # Protect previous query/reference truth and reserved roles. Prior training
    # and anchor support sets remain eligible: campaign policy allows reusing
    # those supports, and they are not held out merely because they were used.
    row_sources = set(root.joinpath('research').rglob('*query_store_rows*.npy'))
    row_sources |= set(root.joinpath('research').rglob('*reference_store_rows*.npy'))
    row_sources |= {
        root / 'qualified-selection/excluded_store_rows.u32.npy',
        hierarchy / 'openalex-confirmation-roles-v1/query_store_rows.u32.npy',
        hierarchy / 'openalex-confirmation-roles-v1/calibration_store_rows.u32.npy',
        TRANSFER / 'wide-roles-v2/openalex/extra-rows.u32.npy',
        TRANSFER / 'evaluation-panels-v1/openalex/query-rows.u32.npy',
        TRANSFER / 'evaluation-panels-v1/openalex/reference-rows.u32.npy',
        TRANSFER / 'incumbent-roles-v2/openalex/query-rows.u32.npy',
        TRANSFER / 'incumbent-roles-v2/openalex/reference-rows.u32.npy',
    }
    row_sources = sorted(p for p in row_sources if p.is_file())
    store_rows: list[np.ndarray] = [np.arange(260_000, dtype=np.uint32)]
    bindings: dict[str, dict] = {}
    source_rows_count = 260_000
    for path in row_sources:
        arr = np.load(path, mmap_mode='r', allow_pickle=False)
        if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f'prior store-row role has invalid dtype/shape: {path}')
        values = np.asarray(arr, dtype=np.int64)
        if values.size and (values.min() < 0 or values.max() >= n):
            raise ValueError(f'prior store-row role is outside candidate store: {path}')
        store_rows.append(values.astype(np.uint32, copy=False))
        bindings[str(path)] = {'sha256': sha256(path), 'rows': len(arr), 'namespace': 'candidate-pool store row'}

    # Prior selection and validation truth sometimes retain canonical source IDs
    # instead of candidate-store indices. Map them through the pinned source map.
    canonical_paths = [
        root / 'selection/reference_rows.u32.npy',
        root / 'selection/query_rows.u32.npy',
        root / 'validation/source-truth/query_source_rows.u32.npy',
        root / 'validation/source-truth/reference_source_rows.u32.npy',
    ]
    canonical_paths = [p for p in canonical_paths if p.is_file()]
    # All previously frozen OpenAlex validation/query panels remain reserved.
    # These arrays are store-row indices, unlike the source-ID maps above.
    hierarchy_queries = sorted(TRANSFER.rglob('query-rows.u32.npy'))
    hierarchy_queries = [p for p in hierarchy_queries if p.parent.name == 'openalex']
    for path in hierarchy_queries:
        arr = np.load(path, mmap_mode='r', allow_pickle=False)
        if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f'prior hierarchy query role has invalid dtype/shape: {path}')
        values = np.asarray(arr, dtype=np.int64)
        if values.size and (values.min() < 0 or values.max() >= n):
            raise ValueError(f'prior hierarchy query role is outside candidate store: {path}')
        store_rows.append(values.astype(np.uint32, copy=False))
        bindings[str(path)] = {
            'sha256': sha256(path), 'rows': len(arr), 'namespace': 'candidate-pool store row',
            'purpose': 'prior validation or heldout query; protected by campaign policy',
        }
    order = np.argsort(source, kind='stable')
    ordered_source = source[order]
    for path in canonical_paths:
        arr = np.load(path, mmap_mode='r', allow_pickle=False)
        if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f'prior canonical-ID role has invalid dtype/shape: {path}')
        values = np.asarray(arr, dtype=np.uint32)
        positions = np.searchsorted(ordered_source, values)
        present = positions < n
        present[present] &= ordered_source[positions[present]] == values[present]
        matched = order[positions[present]].astype(np.uint32, copy=False)
        store_rows.append(matched)
        bindings[str(path)] = {
            'sha256': sha256(path), 'rows': len(arr), 'matched_candidate_rows': int(present.sum()),
            'unmatched_source_ids': int(len(arr) - present.sum()),
            'namespace': 'canonical OpenAlex source row IDs mapped through candidate-pool/source_rows.u32.npy',
        }

    protected = np.unique(np.concatenate(store_rows)).astype(np.uint32, copy=False)
    if protected.size and protected[-1] >= n:
        raise ValueError('protected source rows exceed candidate embedding-store bounds')
    output.mkdir(parents=True, exist_ok=True)
    protected_path = output / 'protected_store_rows.v3.u32.npy'
    temp_path = protected_path.with_suffix('.npy.tmp')
    with temp_path.open('wb') as f:
        np.save(f, protected, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, protected_path)
    bindings[str(source_path)] = {'sha256': sha256(source_path), 'rows': len(source), 'namespace': 'candidate-store index to canonical source row'}
    receipt = {
        'schema': 'openalex-benchmark-protected-roles-v3',
        'status': 'source_roles_bound_pending_identity_component_closure',
        'protected_store_rows_path': str(protected_path),
        'protected_store_rows_sha256': sha256(protected_path),
        'candidate_store_rows': n,
        'protected_unique_store_rows': len(protected),
        'prior_store_index_role_files': len(row_sources) + len(hierarchy_queries),
        'prior_canonical_source_id_files': len(canonical_paths),
        'initial_candidate_evaluation_rows_excluded': 260_000,
        'source_bindings': bindings,
        'limitations': [
            'This receipt binds role row indices and source IDs only; the role builder must remove each protected transitive family/vector component.',
            'Canonical source IDs absent from the candidate pool cannot overlap this candidate store and are counted per input file.',
            'Prior training rows and training anchors were deliberately omitted because campaign policy permits their reuse; only prior heldout/query/reference/validation roles are protected.',
            'The full projection cohort was deliberately omitted: it is the existing map universe, not a heldout query/reference panel.',
            'No embedding values, sealed query vectors, scores, or results were read.'
        ],
    }
    write_json(output / 'protected-role-receipt.v3.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.output), indent=2))
