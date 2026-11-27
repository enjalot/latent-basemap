"""Admit the frozen development-only 1M/2M/4M projection-density truth ladder."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from . import density_curve_truth as producer
from .publish_first_test_gate import binding, read, sha, write
from .review_public_preparation import options


def review(root, packet_path):
    repo = Path(__file__).resolve().parents[2]
    packet = read(packet_path)
    for key in ('manifest', 'role_audit', 'job_spec'):
        assert binding(packet[key]['path']) == packet[key]
    assert packet['registration']['sha256'] == '59d55f7b5762fb23c07405301a9b117a3feeecada95fb55123185d7de7f3ca7c'
    assert sha(packet['registration']['path']) == packet['registration']['sha256']
    assert packet['registration']['density_panel'] == read(packet['registration']['path'])['additional_density_panel']
    assert packet['registration']['density_panel'] == {
        'model_training_rows': 2000000, 'fixed_model': True, 'reference_role': 'proj_4m',
        'nested_reference_counts': [1000000, 2000000, 4000000],
        'source_truth': 'recompute exactly for each reference population'}
    job_path = Path(packet['job_spec']['path']); job = read(job_path)
    assert job['argv'][:3] == [str(repo/'.venv/bin/python'), '-m', 'experiments.benchmark_20261019.density_curve_truth']
    opts = options(job['argv']); mp = Path(packet['manifest']['path']); ap = Path(packet['role_audit']['path'])
    manifest = read(mp); out = Path(opts['--out'][0])
    assert manifest['dataset_id'] == 'openalex-denseon' and packet['manifest_id'] == manifest['manifest_id']
    assert opts == {'--manifest': [str(mp)], '--role-audit': [str(ap)], '--out': [str(out)],
                    '--query-role': ['dev_queries'], '--query-batch': ['128'], '--reference-tile': ['262144'],
                    '--resident-reference-bytes': [str(4*1024**3)], '--stage-reference-bytes': [str(12*1024**3)],
                    '--staging-chunk-rows': ['8192'], '--audit-queries': ['4'], '--global-audit-queries': ['4']}
    assert out.is_relative_to(root) and not out.exists()
    assert (job['threads'], job['memory_gib'], job['seconds'], job['disk_gib']) == (4, 16, 1800, 1)
    assert job['gpu'] is True and job['is_fit'] is False and not job.get('env')
    assert job['expected_outputs'] == [str(out/'density_curve_truth_receipt.json')]
    audit = producer._validate_role_audit(mp, manifest, ap)
    assert audit['manifest_sha256'] == sha(mp)
    roles = {}
    for role, count in [('dev_queries', 4096), ('train_2m', 2000000), ('proj_4m', 4000000)]:
        assert manifest['role_sizes'][role] == count
        rows, ids, rp, ip = producer.truth_roles._role_arrays(mp, manifest, role)
        assert rows.shape == ids.shape == (count,) and rows.dtype.kind in 'iu' and ids.dtype.kind in 'iu'
        roles[role] = {'selectors': binding(rp), 'ids': binding(ip), 'rows': count}
        if role == 'proj_4m':
            assert len(np.unique(rows)) == len(np.unique(ids)) == count
            assert (rows >= 0).all() and (rows < manifest['source']['shape'][0]).all()
    qualified = read(root/'jobs/density-curve-adapter-focused-tests-v10/receipt.json')
    assert qualified['status'] == 'complete' and qualified['returncode'] == 0
    suite = ET.parse(qualified['expected_outputs'][0]).getroot().find('testsuite')
    assert int(suite.attrib['tests']) == 10
    assert all(int(suite.attrib[k]) == 0 for k in ('failures', 'errors', 'skipped'))
    code = {}
    for name in ('density_curve_truth', 'truth_roles', 'schema', 'source_store', 'test_gate', 'truth', 'truth_gpu'):
        cp = repo/'experiments/benchmark_20261019'/(name+'.py'); relative = str(cp.relative_to(repo))
        digest = sha(cp)
        assert packet['code_sha256'][str(cp)] == digest
        for key in ('source_snapshot_before', 'source_snapshot_after'):
            assert read(qualified[key]['path'])['files'][relative] == digest
        assert sha(root/'code/objects'/digest) == digest
        code[relative] = digest
    assert code['experiments/benchmark_20261019/density_curve_truth.py'] == '8bd808366ad1e4a82d23bf9a91122ea181bc4ef0152064cadcd6c7c564f84100'
    opened = []; original_open = producer.truth_roles._open_verified_source_store; mkdir = Path.mkdir
    class BeforeAllocation(Exception):
        pass
    def track(*args, **kwargs):
        value = original_open(*args, **kwargs); opened.append(value[0]); return value
    def stop(path, *args, **kwargs):
        if path.resolve() == out.resolve():
            raise BeforeAllocation()
        return mkdir(path, *args, **kwargs)
    try:
        with patch.object(producer.truth_roles, '_open_verified_source_store', track), patch.object(Path, 'mkdir', stop):
            try:
                producer.build_density_curve_truth(mp, ap, out)
            except BeforeAllocation:
                pass
            else:
                raise AssertionError('producer missed its pre-query allocation boundary')
    finally:
        for store in opened:
            store.close()
    assert len(opened) == 1 and not out.exists()
    source_bytes = 4000000*int(manifest['source']['shape'][1])*np.dtype(manifest['source']['dtype']).itemsize
    planning_bytes = source_bytes + 4*4000000*8 + 2*262144*768*4 + 2*1024**3
    assert source_bytes <= 12*1024**3 and planning_bytes < 16*1024**3
    return {'schema': 'manager-density-truth-admission-v1', 'status': 'admitted', 'failures': [],
            'reviewed_utc': datetime.now(timezone.utc).isoformat(), 'packet': binding(packet_path),
            'job': binding(job_path), 'role_bindings': roles, 'unchanged_qualified_code': code,
            'qualification_execution': binding(root/'jobs/density-curve-adapter-focused-tests-v10/receipt.json'),
            'qualification_snapshot_limit': 'Production modules are retained by both snapshots; top-level tests are outside the scheduler source-snapshot scope. JUnit records ten passing cases.',
            'actual_producer_preflight': 'passed before source-vector reads or output allocation',
            'source_vector_values_read': False, 'test_role_values_read': False,
            'maximum_source_stage_bytes': source_bytes, 'planning_host_bytes': planning_bytes,
            'reviewer': binding(__file__), 'completed_truth_review_required': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'packet', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args(); assert not args.output.exists()
    value = review(args.root, args.packet); write(args.output, value)
    print(json.dumps({'status': value['status'], 'output': binding(args.output)}))
