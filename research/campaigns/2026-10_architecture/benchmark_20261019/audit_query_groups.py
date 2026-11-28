"""Bind query resampling groups to full-source family/vector connectivity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .audit_roles import file_sha, key_edges


def run(manifest_path, output_dir):
    started = time.monotonic()
    manifest_path, output = Path(manifest_path).resolve(), Path(output_dir).resolve()
    manifest = json.loads(manifest_path.read_text())
    identity = manifest['identity_audit']
    bound = []
    for sidecar in identity['sidecars']:
        if file_sha(sidecar['path']) != sidecar['sha256']:
            raise ValueError(f"identity sidecar changed: {sidecar['path']}")
        bound.append(sidecar)
    keys = {'stable_id': np.load(manifest['source']['row_id_path'], mmap_mode='r')}
    keys.update({name: np.load(entry['path'], mmap_mode='r')
                 for name, entry in identity['family_ids'].items()})
    keys['exact_vector'] = np.load(identity['exact_vector_digests']['path'], mmap_mode='r')
    edges = [key_edges(key) for key in keys.values()]
    n = len(keys['stable_id'])
    labels = np.arange(n, dtype=np.uint32 if n < 2**32 else np.uint64)
    active = np.unique(np.concatenate([array for pair in edges for array in pair]))
    iterations = 0
    while True:
        before = labels[active].copy()
        for left, right in edges:
            np.minimum.at(labels, left, labels[right])
            np.minimum.at(labels, right, labels[left])
        iterations += 1
        if np.array_equal(before, labels[active]):
            break
        if iterations > 1000:
            raise ValueError('identity component propagation did not converge')
    output.mkdir(parents=True, exist_ok=True)
    roles = {}
    for role in ['dev_queries', 'test_queries']:
        path = manifest_path.parent / manifest['role_arrays'][role]
        if file_sha(path) != manifest['role_array_sha256'][role]:
            raise ValueError('query selectors changed')
        rows = np.load(path, mmap_mode='r')
        groups = labels[rows]
        target = output / f'{role}.component_ids.npy'
        np.save(target, groups, allow_pickle=False)
        _, counts = np.unique(groups, return_counts=True)
        roles[role] = {'path': str(target), 'sha256': file_sha(target),
                       'ordered_selector_sha256': file_sha(path), 'query_count': len(rows),
                       'components': len(counts), 'repeated_components': int((counts > 1).sum()),
                       'largest_query_component': int(counts.max()),
                       'resampling_unit': 'family' if np.any(counts > 1) else 'query'}
    receipt = {'schema': 'benchmark-query-resampling-identity-v1', 'status': 'passed',
               'manifest_path': str(manifest_path), 'manifest_sha256': file_sha(manifest_path),
               'manifest_id': manifest['manifest_id'], 'roles': roles,
               'definition': 'minimum global source-store row in each connected component of all family keys, stable IDs and exact-vector identities; full source universe includes noncandidate bridge rows',
               'identity_edges': {name: len(pair[0]) for name, pair in zip(keys, edges)},
               'iterations': iterations, 'bound_sidecars': bound,
               'sealed_access': 'query selectors and identity keys only; no embeddings, cohort labels, maps or outcomes',
               'seconds': time.monotonic() - started, 'code_sha256': file_sha(__file__)}
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': 'passed', 'roles': roles, 'seconds': receipt['seconds']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run(args.manifest, args.output)
