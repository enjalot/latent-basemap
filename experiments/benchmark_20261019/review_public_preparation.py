"""Manager admission checks for public truth and byte-preserving source staging."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .publish_first_test_gate import binding, read, sha, write
from .schema import validate_manifest
from .source_store import open_verified_store


def options(argv):
    result = {}
    i = 3
    while i < len(argv):
        key = argv[i]
        assert key.startswith('--') and i + 1 < len(argv)
        result.setdefault(key, []).append(argv[i + 1])
        i += 2
    return result


def review_truth(root, paths):
    results = []
    for path in paths:
        job = read(path)
        assert job['argv'][:3] == [str(Path(__file__).resolve().parents[2]/'.venv/bin/python'),
                                  '-m', 'experiments.benchmark_20261019.truth_roles']
        opts = options(job['argv'])
        manifest_path = Path(opts['--manifest'][0]).resolve()
        manifest = read(manifest_path)
        validate_manifest(manifest, require_verified=True)
        dataset = manifest['dataset_id']
        audit_path = root/'reports'/({
            'jina-multilingual': 'jina-multilingual-rowwise-role-independent-audit-v3.json',
            'minilm-mix': 'minilm-mix-role-independent-audit-v5d.json'}[dataset])
        audit = read(audit_path)
        assert audit['status'] == 'passed' and not audit['failures']
        assert audit['manifest_sha256'] == sha(manifest_path)
        assert audit['manifest_id'] == manifest['manifest_id']
        expected = {'--manifest': [str(manifest_path)], '--out': opts['--out'],
                    '--query-role': opts['--query-role'], '--query-batch': ['128'],
                    '--reference-tile': ['262144'], '--resident-reference-bytes': [str(4*1024**3)],
                    '--stage-reference-bytes': [str(6*1024**3)], '--staging-chunk-rows': ['8192'],
                    '--audit-queries': ['4'], '--global-audit-queries': ['4'],
                    '--reference-panel': ['ref-train-512k', 'ref-heldout', '3x-train-512k']}
        query_role = opts['--query-role'][0]
        assert query_role in ('dev_queries', 'train_512k')
        if query_role == 'train_512k':
            expected['--query-prefix-rows'] = ['4096']
        assert opts == expected
        out = Path(opts['--out'][0]).resolve()
        assert out.is_relative_to(root.resolve()) and not out.exists()
        assert job['threads'] == 4 and job['memory_gib'] == 12 and job['disk_gib'] == 1
        assert job['seconds'] == {'jina-multilingual': 1200, 'minilm-mix': 1800}[dataset]
        assert job['gpu'] is True and job['is_fit'] is False and not job.get('env')
        assert job['expected_outputs'] == [str(out/dataset/'density_truth_receipt.json')]
        roles = {'dev_queries': 4096, 'train_512k': 524288,
                 'ref_heldout': 1000000, 'proj_1m': 1048576}
        bindings = {}
        for role, count in roles.items():
            assert manifest['role_sizes'][role] == count
            for key, hashes in [('role_arrays', 'role_array_sha256'), ('role_id_arrays', 'role_id_sha256')]:
                p = Path(manifest[key][role])
                p = p if p.is_absolute() else manifest_path.parent/p
                assert sha(p) == manifest[hashes][role]
                a = np.load(p, mmap_mode='r', allow_pickle=False)
                assert a.shape == (count,) and a.dtype.kind in 'iu'
                bindings[key+':'+role] = binding(p)
        with open_verified_store(manifest['source']) as store:
            assert list(store.shape) == manifest['source']['shape']
            identity = store.identity
        results.append({'job': binding(path), 'dataset': dataset, 'query_role': query_role,
                        'role_manifest': binding(manifest_path), 'role_audit': binding(audit_path),
                        'role_metadata': bindings, 'source_identity': identity})
    return {'jobs': results, 'source_vector_values_read': False,
            'scope': 'Public dev and fitted source truth; fixed 512K three-panel recipe.'}


def review_cache(root, paths):
    from . import stage_public_source_roles as producer
    assert len(paths) == 1
    path = paths[0]
    job = read(path)
    inputs = job['input_bindings']
    for item in inputs.values():
        if isinstance(item, dict) and 'path' in item:
            assert sha(item['path']) == item['sha256']
    assert inputs['implementation']['sha256'] == sha(producer.__file__)
    assert inputs['implementation']['sha256'] == '9018959980a4b53659d91aee8e625a3151a21d714db6000db0ea66dec6b1ede8'
    manifest_path = Path(inputs['role_manifest']['path']).resolve()
    audit_path = Path(inputs['role_audit']['path']).resolve()
    out = root/'datasets/monet-dino-full/public-source-cache-rowwise512k-v1'
    roles = ['dev_queries', 'ref_heldout', 'proj_1m']
    assert inputs['roles'] == roles
    assert job['argv'] == [str(Path(__file__).resolve().parents[2]/'.venv/bin/python'), '-m',
                           'experiments.benchmark_20261019.stage_public_source_roles',
                           '--manifest', str(manifest_path), '--role-audit', str(audit_path),
                           '--role-audit-sha256', inputs['role_audit']['sha256'],
                           '--output-dir', str(out), '--roles', *roles, '--block-rows', '8192']
    assert (job['threads'], job['memory_gib'], job['disk_gib'], job['seconds']) == (4, 8, 8, 1200)
    assert job['gpu'] is False and job['is_fit'] is False and not job.get('env')
    assert job['expected_outputs'] == [str(out/'stage_receipt.json')] + [
        str(out/(role+suffix)) for role in roles for suffix in ('.vectors.npy', '.row_digests.v16.npy')]
    manifest = read(manifest_path)
    validate_manifest(manifest, require_verified=True)
    with open_verified_store(manifest['source']) as store:
        assert list(store.shape) == manifest['source']['shape']
        source_identity = store.identity
    original_mkdir = Path.mkdir

    class MetadataComplete(Exception):
        pass

    def stop_before_output_allocation(self, *args, **kwargs):
        if self.resolve() == out.resolve():
            raise MetadataComplete()
        return original_mkdir(self, *args, **kwargs)

    with patch.object(Path, 'mkdir', stop_before_output_allocation):
        try:
            producer.stage_public_source_roles(manifest_path=manifest_path,
                role_audit_path=audit_path, role_audit_sha256=inputs['role_audit']['sha256'],
                output_dir=out, roles=tuple(roles), block_rows=8192)
        except MetadataComplete:
            pass
        else:
            raise AssertionError('producer did not reach its output-allocation boundary')
    assert not out.exists()
    count = sum(manifest['role_sizes'][role] for role in roles)
    assert count == 2052672
    return {'job': binding(path), 'implementation': binding(producer.__file__),
            'source_identity': source_identity, 'input_bindings': inputs,
            'selected_rows': count, 'vector_payload_bytes': count*1536*2,
            'role_digest_payload_bytes': count*16,
            'actual_producer_metadata_preflight': 'passed before output directory or vector allocation',
            'source_vector_values_read': False, 'test_role_values_read': False,
            'scope': 'Byte-preserving public cache only; search adapter needs separate review.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', choices=['truth', 'cache'], required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--spec', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists()
    result = (review_truth if a.kind == 'truth' else review_cache)(a.root, a.spec)
    result.update(schema='benchmark-manager-public-preparation-admission-v1', status='admitted',
                  failures=[], reviewed_utc=datetime.now(timezone.utc).isoformat(), reviewer=binding(__file__))
    write(a.output, result)
    print(json.dumps({'status': result['status'], 'output': binding(a.output)}))


if __name__ == '__main__':
    main()
