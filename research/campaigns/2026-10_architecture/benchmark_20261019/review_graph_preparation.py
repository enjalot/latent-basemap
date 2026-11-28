"""Review gathered public training support before an unchanged graph build."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .review_ready_neural import FREEZE_SHA, binding, execution, read, sha


def review(root, job_path, audit_path, freeze):
    repo = Path(__file__).resolve().parents[2]
    job = read(job_path)
    assert job['gpu'] is True and job['is_fit'] is False and job['threads'] == 4
    assert 0 < job['memory_gib'] <= 44 and 0 < job['disk_gib'] <= 2 and 0 < job['seconds'] <= 900
    assert job['argv'][0] == '/data/latent-basemap/cuml-env/bin/python'
    assert job['argv'][1] == str(repo / 'experiments/benchmark_20261019/graph.py') and len(job['argv']) == 3
    assert sha(job['argv'][1]) == 'aa3e47a997ed3d6a0e427357ea127eca8fe12633dc746c30342840228128ddc3'
    spec_path = Path(job['argv'][2]); spec = read(spec_path)
    expected = {'audit_queries': 256, 'audit_seed': 20261019, 'candidate_degree': 64,
                'exact_tile_rows': 131072, 'gate_mean_recall': .95, 'gate_p10_recall': .9,
                'k': 15, 'max_iterations': 20, 'termination_threshold': .001}
    assert all(spec[k] == v for k, v in expected.items())
    assert 0 < spec['gpu_memory_cap_bytes'] <= 28 * 1024**3
    assert not Path(spec['output_dir']).exists()
    assert job['expected_outputs'] == [str(Path(spec['output_dir']) / 'graph_receipt.json')]
    gather_path = Path(spec['gather_receipt_path']); gather = read(gather_path)
    mp = Path(gather['role_manifest_path']); manifest = read(mp); audit = read(audit_path)
    assert audit['status'] == 'passed' and audit['failures'] == []
    assert sha(mp) == gather['role_manifest_sha256'] == audit['manifest_sha256']
    assert manifest['manifest_id'] == gather['role_manifest_id'] == spec['source_manifest_id']
    assert gather['status'] == 'complete' and gather['output_cast'] == 'none'
    n = gather['rows']; role = gather['role_name']
    assert {'dataset': manifest['dataset_id'], 'method': 'N2', 'training_size': n} in freeze['cells']
    assert role == {524288: 'train_512k', 2000000: 'train_2m', 4000000: 'train_4m'}[n]
    assert manifest['role_sizes'][role] == n
    identity = gather['role_identity']; assert identity == spec['role_identity']
    for key, section, hashes in [('ordered_ids', 'role_id_arrays', 'role_id_sha256'),
                                ('store_rows', 'role_arrays', 'role_array_sha256')]:
        p = Path(manifest[section][role]); p = p if p.is_absolute() else mp.parent / p
        assert Path(identity[key + '_path']).resolve() == p.resolve()
        assert sha(p) == identity[key + '_sha256'] == manifest[hashes][role]
        values = np.load(p, mmap_mode='r', allow_pickle=False)
        assert values.shape == (n,) and values.dtype.kind in 'iu'
    vectors = Path(spec['inputs']['train_vectors'])
    assert vectors.resolve() == Path(gather['output']['path']).resolve()
    assert sha(vectors) == gather['output']['sha256']
    a = np.load(vectors, mmap_mode='r', allow_pickle=False)
    assert a.shape == (n, gather['dimensions']) == (n, manifest['source']['shape'][1])
    assert a.dtype == np.dtype(gather['dtype']) == np.dtype(gather['source_dtype']) == np.dtype(manifest['source']['dtype'])
    assert spec['source_vector_store_identity'] == gather['source_vector_store_identity']['source_vector_store_identity']
    gather_execution = execution(root, gather_path)
    executed = read(gather_execution['path'])
    snapshots = [read(executed[key]['path'])['files']
                 for key in ('source_snapshot_before', 'source_snapshot_after')]
    dependencies = {}
    for name in ('gather_role', 'native_fit', 'source_store', 'schema'):
        relative = f'experiments/benchmark_20261019/{name}.py'
        digest = sha(repo / relative)
        assert snapshots[0][relative] == snapshots[1][relative] == digest
        assert sha(root / 'code/objects' / digest) == digest
        dependencies[relative] = digest
    return {'dataset': manifest['dataset_id'], 'training_rows': n, 'source_dtype': a.dtype.str,
            'dimensions': a.shape[1], 'job': binding(job_path), 'spec': binding(spec_path),
            'manifest': binding(mp), 'role_audit': binding(audit_path), 'gather': binding(gather_path),
            'gather_execution': gather_execution, 'gather_executed_dependencies': dependencies,
            'unrelated_gather_source_changes': executed['source_files_changed_during_job'],
            'vector_sha256': gather['output']['sha256'],
            'unchanged_graph_recipe': expected, 'qualified_graph_required_before_fuzzy_or_fit': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); fp = args.root / 'registrations/evaluation-freeze-v1.json'
    assert sha(fp) == FREEZE_SHA
    result = {'schema': 'manager-graph-preparation-admission-v1', 'status': 'admitted',
              'issued_by': '/root', 'issued_utc': datetime.now(timezone.utc).isoformat(),
              'freeze': binding(fp), 'request': binding(args.request), 'reviewer': binding(__file__),
              'test_values_read': False, 'gathered_vector_bytes_hashed': True,
              'jobs': [review(args.root, Path(x['job']), Path(x['role_audit']), read(fp))
                       for x in read(args.request)['jobs']],
              'resource_policy': 'Single GPU, total24CPU/88GiB host, available20GiB host,30GiBVRAM; scheduler enforces cost/disk/deadline.'}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'output': str(args.output), 'sha256': sha(args.output), 'status': 'admitted'}))


if __name__ == '__main__':
    main()
