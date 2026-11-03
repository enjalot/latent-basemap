"""Create an indexed cache of paired DINO PCA vectors from a frozen assignment.

The transform repeats the exact 20,000-row physical-shard arithmetic used by
the blind full-source digest pass. Without a test gate, the sealed test role is
not read and is omitted from the cache. With a gate, verification happens
before opening the vector store or PCA inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path

import numpy as np

from .source_store import open_verified_store
from .test_gate import require_test_gate


ROLES = ('train_512k', 'train_2m', 'train_4m', 'dev_queries', 'test_queries',
         'ref_heldout', 'proj_1m', 'proj_4m', 'proj_8m')
OUTPUT_FLUSH_ROWS = 131_072


def release_mmap_pages(array) -> None:
    """Drop clean file-backed pages after their values are no longer needed."""
    mapping = getattr(array, '_mmap', None)
    if mapping is not None and hasattr(mapping, 'madvise') and hasattr(mmap, 'MADV_DONTNEED'):
        mapping.madvise(mmap.MADV_DONTNEED)


def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def resolve(manifest_path: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else manifest_path.parent / p


def claim_output_directory(value: str | Path) -> Path:
    """Claim a new cache destination before reading large source artifacts."""
    out_dir = Path(value).resolve()
    if out_dir.exists():
        raise FileExistsError(f'PCA cache output directory already exists: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir


def derive_gate_bindings(assignment: dict, assignment_path: Path,
                         pca_receipt_path: Path, pca_receipt: dict):
    """Derive test-gate inputs from the files this writer will actually use.

    The gate spec supplies only the manager grant selector.  It cannot choose
    arbitrary context/artifact paths that the caller then echoes back.
    """
    source = assignment['source']
    source_manifest = resolve(assignment_path, source['vector_manifest_path']).resolve()
    source_receipt = resolve(assignment_path, source['vector_receipt_path']).resolve()
    pca_receipt_path = pca_receipt_path.resolve()
    model_path = resolve(pca_receipt_path, pca_receipt['pca_transform']['model_path']).resolve()
    model_manifest_path = resolve(
        pca_receipt_path, pca_receipt['pca_transform']['manifest_path']).resolve()
    expected = {
        source_manifest: source['vector_manifest_sha256'],
        source_receipt: source['vector_receipt_sha256'],
        pca_receipt_path: sha(pca_receipt_path),
        model_path: pca_receipt['pca_transform']['model_sha256'],
        model_manifest_path: pca_receipt['pca_transform']['manifest_sha256'],
    }
    for path, digest in expected.items():
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f'actual PCA gate input changed or missing: {path}')
    context = {
        'cache_schema': 'monet-dino-pca768-selected-source-cache-v1',
        'transform': 'frozen-monet-dino-pca768-fp32-project-renormalize-fp16-v1',
        'physical_block_rows': 20_000,
        'blas_threads': 4,
        'pca_digest_receipt_sha256': sha(pca_receipt_path),
    }
    artifacts = {
        'source_vector_manifest': str(source_manifest),
        'source_vector_receipt': str(source_receipt),
        'pca_digest_receipt': str(pca_receipt_path),
        'pca_model': str(model_path),
        'pca_model_manifest': str(model_manifest_path),
        'cache_writer': str(Path(__file__).resolve()),
    }
    return context, artifacts


def run(spec_path: Path) -> dict:
    spec = json.loads(spec_path.read_text())
    # Fail before role arrays, source stores, model payloads, or digests are
    # opened. A retry must use a new immutable output directory.
    out_dir = claim_output_directory(spec['output_dir'])
    assignment_path = Path(spec['assignment_manifest_path']).resolve()
    assignment = json.loads(assignment_path.read_text())
    if assignment.get('dataset_id') not in {'monet-dino-full', 'monet-dino-pca768'}:
        raise ValueError('assignment must be the audited paired DINO role draft')
    if assignment.get('identity_status') != 'verified':
        raise ValueError('paired DINO identity assignment is not verified')

    # Load every non-test role selector and stable ID; never touch test arrays
    # unless the assignment is explicitly covered by a blind preprocessing gate.
    role_rows: dict[str, np.ndarray] = {}
    test_present = False
    for role in ROLES:
        if role == 'test_queries' and not spec.get('test_gate'):
            continue
        row_path = resolve(assignment_path, assignment['role_arrays'][role])
        id_path = resolve(assignment_path, assignment['role_id_arrays'][role])
        rows = np.load(row_path, mmap_mode='r', allow_pickle=False)
        ids = np.load(id_path, mmap_mode='r', allow_pickle=False)
        if (sha(row_path) != assignment['role_array_sha256'][role] or
                sha(id_path) != assignment['role_id_sha256'][role]):
            raise ValueError(f'role selector binding changed: {role}')
        if rows.ndim != 1 or ids.ndim != 1 or rows.shape != ids.shape:
            raise ValueError(f'role rows and stable IDs are misaligned: {role}')
        if not np.array_equal(rows.astype(np.uint64), ids.astype(np.uint64)):
            raise ValueError(f'paired DINO stable IDs must equal original global source rows: {role}')
        role_rows[role] = np.asarray(rows, dtype=np.uint64)
        if role == 'test_queries':
            test_present = True

    source = assignment['source']
    source_manifest = resolve(assignment_path, source['vector_manifest_path']).resolve()
    source_receipt = resolve(assignment_path, source['vector_receipt_path']).resolve()
    pca_receipt_path = Path(spec['pca_digest_receipt']).resolve()
    pca_receipt = json.loads(pca_receipt_path.read_text())
    if pca_receipt.get('status') != 'complete' or pca_receipt['dataset_id'] != 'monet-dino-pca768':
        raise ValueError('full-source PCA identity receipt is not complete')

    gate_receipt = None
    if test_present:
        gate_cfg = spec['test_gate']
        gate_context, gate_artifacts = derive_gate_bindings(
            assignment, assignment_path, pca_receipt_path, pca_receipt)
        gate_receipt = require_test_gate(
            gate_cfg, purpose='pca_materialization', dataset='monet-dino-pca768',
            role_manifest_path=assignment_path, context=gate_context,
            artifacts=gate_artifacts)

    all_rows = np.unique(np.concatenate(list(role_rows.values())))
    if not len(all_rows):
        raise ValueError('no role rows selected for cache')
    if list(source['shape']) != [103_816_750, 1536] or source['dtype'] != '<f2':
        raise ValueError('assignment does not use the registered full DINO source contract')
    pca_digests_path = resolve(pca_receipt_path, pca_receipt['digests']['path']).resolve()
    if sha(pca_digests_path) != pca_receipt['digests']['sha256']:
        raise ValueError('PCA digest sidecar changed')
    expected = np.load(pca_digests_path, mmap_mode='r', allow_pickle=False)
    if expected.shape != (source['shape'][0],) or expected.dtype != np.dtype('V16'):
        raise ValueError('PCA digest sidecar has unexpected shape/dtype')
    model_path = resolve(pca_receipt_path, pca_receipt['pca_transform']['model_path']).resolve()
    pca_manifest_path = resolve(
        pca_receipt_path, pca_receipt['pca_transform']['manifest_path']).resolve()
    if sha(model_path) != pca_receipt['pca_transform']['model_sha256']:
        raise ValueError('frozen PCA model hash changed')
    if sha(pca_manifest_path) != pca_receipt['pca_transform']['manifest_sha256']:
        raise ValueError('frozen PCA model manifest hash changed')
    pca = np.load(model_path, allow_pickle=False)
    mean = np.ascontiguousarray(pca['mean'], dtype=np.float32)
    components = np.ascontiguousarray(pca['components'], dtype=np.float32)
    if hashlib.sha256(mean.tobytes()).hexdigest() != pca_receipt['pca_transform']['mean_sha256']:
        raise ValueError('PCA mean differs from the qualified transform')
    if hashlib.sha256(components.tobytes()).hexdigest() != pca_receipt['pca_transform']['components_sha256']:
        raise ValueError('PCA components differ from the qualified transform')

    vectors_path = out_dir / 'vectors.f16.npy'
    rows_path = out_dir / 'ordered_source_rows.u64.npy'
    vectors = np.lib.format.open_memmap(vectors_path, mode='w+', dtype='<f2', shape=(len(all_rows), 768))
    np.save(rows_path, all_rows.astype('<u8', copy=False), allow_pickle=False)
    row_out = 0
    next_flush_rows = OUTPUT_FLUSH_ROWS
    selected_digests = hashlib.sha256()
    mismatches = 0
    threadpoolctl = __import__('threadpoolctl')
    with open_verified_store(source) as store, threadpoolctl.threadpool_limits(limits=4):
        # Crucial: block starts restart at each physical source shard, matching
        # hash_dino_pca.py rather than using global 20K-aligned windows.
        for shard_index, shard in enumerate(store.arrays):
            base = int(store.offsets[shard_index])
            for local_lo in range(0, len(shard), 20_000):
                local_hi = min(local_lo + 20_000, len(shard))
                global_lo, global_hi = base + local_lo, base + local_hi
                left = int(np.searchsorted(all_rows, global_lo, side='left'))
                right = int(np.searchsorted(all_rows, global_hi, side='left'))
                if left == right:
                    continue
                block = store.read_rows(np.arange(global_lo, global_hi, dtype=np.int64)).astype(np.float32)
                projected = (block - mean) @ components
                norms = np.linalg.norm(projected, axis=1, keepdims=True)
                projected /= norms + np.float32(1e-12)
                stored = projected.astype(np.float16)
                local_selected = all_rows[left:right].astype(np.int64) - global_lo
                selected = np.ascontiguousarray(stored[local_selected])
                for j, row in enumerate(selected):
                    digest = hashlib.blake2b(memoryview(row).cast('B'), digest_size=16).digest()
                    source_id = int(all_rows[left + j])
                    if np.void(digest) != expected[source_id]:
                        mismatches += 1
                    selected_digests.update(digest)
                vectors[left:right] = selected
                del block, projected, stored, selected
                row_out += right - left
                store.release()
                if row_out >= next_flush_rows:
                    # Flush before dropping dirty output pages so the indexed
                    # cache can be streamed under a small resident-memory cap.
                    vectors.flush()
                    release_mmap_pages(vectors)
                    release_mmap_pages(expected)
                    next_flush_rows = row_out + OUTPUT_FLUSH_ROWS
    vectors.flush()
    del vectors
    if row_out != len(all_rows) or mismatches:
        raise ValueError(f'PCA selected cache failed row coverage/digest match: {row_out}/{len(all_rows)}, mismatches={mismatches}')
    vector_stat, row_stat = vectors_path.stat(), rows_path.stat()
    records = {
        'vectors': {'path': str(vectors_path.resolve()), 'shape': [len(all_rows), 768], 'dtype': '<f2',
                    'bytes': vector_stat.st_size, 'mtime_ns': vector_stat.st_mtime_ns,
                    'sha256': sha(vectors_path)},
        'ordered_source_rows': {'path': str(rows_path.resolve()), 'shape': [len(all_rows)], 'dtype': '<u8',
                                'bytes': row_stat.st_size, 'mtime_ns': row_stat.st_mtime_ns,
                                'sha256': sha(rows_path)},
    }
    manifest = {
        'schema': 'monet-dino-pca768-selected-source-cache-v1',
        'dataset_id': 'monet-dino-pca768', 'expected_rows': source['shape'][0],
        'dimension': 768, 'dtype': '<f2', 'cached_rows': int(len(all_rows)),
        **records,
        'assignment': {'path': str(assignment_path), 'sha256': sha(assignment_path),
                       'manifest_id': assignment['manifest_id']},
        'pca_identity_receipt': {'path': str(pca_receipt_path), 'sha256': sha(pca_receipt_path)},
        'source_identity': {'vector_manifest_path': str(source_manifest),
                            'vector_manifest_sha256': source['vector_manifest_sha256'],
                            'vector_receipt_path': str(source_receipt),
                            'vector_receipt_sha256': source['vector_receipt_sha256']},
        'test_gate_receipt': gate_receipt,
        'test_role_included': test_present,
        'checks': {'test_vectors_not_opened_without_gate': True,
                   'inference_or_scoring_performed': False, 'test_outcomes_read': False,
                   'physical_block_rows': 20_000, 'blas_threads': 4,
                   'output_flush_rows': OUTPUT_FLUSH_ROWS,
                   'output_mmap_release': 'flush then MADV_DONTNEED at each completed threshold',
                   'pca_digest_mmap_release': 'MADV_DONTNEED at each output threshold',
                   'full_source_physical_blocks_read': True,
                   'selected_digest_match_count': int(len(all_rows)), 'selected_digest_mismatch_count': 0},
    }
    manifest_path = out_dir / 'cache-manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    receipt = {**manifest, 'status': 'complete', 'source_manifest': {
        'path': str(manifest_path.resolve()), 'sha256': sha(manifest_path)},
        'match_count': int(len(all_rows)), 'mismatch_count': 0}
    receipt_path = out_dir / 'cache-receipt.json'
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    return {'manifest': str(manifest_path), 'receipt': str(receipt_path),
            'cached_rows': len(all_rows), 'test_role_included': test_present,
            'match_count': len(all_rows), 'mismatch_count': mismatches}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.spec), indent=2))


if __name__ == '__main__':
    main()
