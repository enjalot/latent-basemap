"""Freeze a family-disjoint successor without changing the original sample."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from common import ROOT, REVISION, sha256, write_json, disk_guard


def retained_pool_rows(hashes, pool_offset):
    """First occurrence wins; evaluation precedes the priority-ordered pool."""
    _, first = np.unique(hashes, return_index=True)
    return np.sort(first[first >= pool_offset]).astype('<u4')


def load_qualified(root, verify_vectors=False):
    out = root / 'qualified-selection'
    result = json.loads((out / 'complete.json').read_text())
    if result['status'] != 'passed' or result['revision'] != REVISION:
        raise ValueError('No qualified training selection')
    source = root / 'candidate-pool'
    for name, expected in result['parent_bindings'].items():
        if sha256(source / name) != expected:
            raise ValueError(f'Changed parent artifact: {name}')
    for name, info in result['files'].items():
        if sha256(out / name) != info['sha256']:
            raise ValueError(f'Changed qualified selection: {name}')
    if verify_vectors:
        complete = json.loads((source / 'complete.json').read_text())
        if sha256(source / 'embeddings.f16.npy') != complete['files']['embeddings.f16.npy']['sha256']:
            raise ValueError('Changed vector store')
    return result, np.load(out / 'pool_store_rows.u32.npy', mmap_mode='r')


def run(root):
    started = time.monotonic()
    source, out = root / 'candidate-pool', root / 'qualified-selection'
    if out.exists():
        return load_qualified(root)[0]
    selection = json.loads((source / 'selection.json').read_text())
    complete = json.loads((source / 'complete.json').read_text())
    audit = json.loads((source / 'identity-audit.json').read_text())
    if complete['status'] != 'complete' or complete['revision'] != REVISION:
        raise ValueError('Invalid source gather')
    if audit['complete_sha256'] != sha256(source / 'complete.json') or audit['selection_sha256'] != sha256(source / 'selection.json'):
        raise ValueError('Unbound identity audit')
    if audit['text_hash']['unique_families'] != selection['rows']:
        raise ValueError('This successor requires unique text identities in the parent')
    if audit['embedding_hash']['reference_query_overlap_families']:
        raise ValueError('Frozen reference/query roles have an overlap')
    # Bind and recheck the gathered bytes before deriving any fit inputs.
    for name, info in {**complete['files'], **selection['files']}.items():
        if sha256(source / name) != info['sha256']:
            raise ValueError(f'Changed source artifact: {name}')
    if sha256(source / 'embedding_hash.v16.npy') != audit['embedding_hash_sha256']:
        raise ValueError('Changed effective identities')
    hashes = np.load(source / 'embedding_hash.v16.npy', mmap_mode='r')
    ids = np.load(source / 'source_rows.u32.npy', mmap_mode='r')
    offset = selection['roles']['pool']['offset']
    keep = retained_pool_rows(hashes, offset)
    heldout = np.unique(hashes[:offset])
    pool = hashes[offset:]
    overlap = np.isin(pool, heldout)
    excluded = np.setdiff1d(np.arange(offset, len(ids), dtype='<u4'), keep, assume_unique=True)
    qualified_hashes = hashes[keep]
    if len(np.unique(qualified_hashes)) != len(keep) or np.any(np.isin(qualified_hashes, heldout)):
        raise ValueError('Successor family separation failed')
    flags = np.load(root / 'supplied-atlas/flags.u8.npy', mmap_mode='r')
    if np.any((flags[ids[keep]] & 3) != 1):
        raise ValueError('Ineligible qualified training row')
    disk_guard(root, len(keep) * 8 + 2**30)
    out.mkdir()
    np.save(out / 'pool_store_rows.u32.npy', keep)
    np.save(out / 'pool_source_rows.u32.npy', ids[keep])
    np.save(out / 'excluded_store_rows.u32.npy', excluded)
    changes = {str(n): int(np.count_nonzero(keep[:n] >= offset + n)) for n in [2_000_000, 4_000_000, 12_000_000]}
    result = {
        'schema': 'openalex-qualified-selection-v1', 'status': 'passed', 'revision': REVISION,
        'parent_bindings': {name: sha256(source / name) for name in ['complete.json', 'selection.json', 'identity-audit.json', 'embedding_hash.v16.npy']},
        'pool_rows': len(keep), 'removed_pool_rows': len(excluded),
        'removed_pool_rows_matching_evaluation': int(overlap.sum()),
        'removed_internal_duplicate_pool_rows': int(len(excluded) - overlap.sum()),
        'evaluation_roles': selection['roles'] | {'pool': 'successor noncontiguous store indices'},
        'evaluation_split': selection['evaluation_split'],
        'evaluation_ids_unchanged': True,
        'evaluation_unique_vector_families': len(heldout), 'evaluation_rows': offset,
        'qualified_pool_unique_vector_families': len(keep), 'evaluation_pool_overlap_families': 0,
        'policy': 'Keep evaluation fixed. Exclude every pool vector identical to evaluation; retain earliest priority per remaining exact-vector family. Refill nested uniform 2M/4M/12M from retained priority order. Full projection cohort unchanged.',
        'uniform_replacement_rows_per_rung': changes,
        'index_namespace': 'pool_store_rows are absolute positions in candidate-pool/embeddings.f16.npy; pool_source_rows are pinned canonical source IDs',
        'files': {name: {'sha256': sha256(out / name), 'bytes': (out / name).stat().st_size} for name in ['pool_store_rows.u32.npy', 'pool_source_rows.u32.npy', 'excluded_store_rows.u32.npy']},
        'wall_seconds': time.monotonic() - started,
    }
    write_json(out / 'complete.json', result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    run(parser.parse_args().root)
