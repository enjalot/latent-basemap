"""Admit fresh scalar witnesses for unchanged legacy public OA512 scores."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .publish_first_test_gate import binding, read, sha, write


def review(root, plan_path, output):
    assert not output.exists()
    assert sha(plan_path) == 'b468814fe933d0a3fdc6cbe0290e5bd0af492d5aa75c75d7f97e900475ee8ee6'
    plan = read(plan_path)
    assert plan['schema'] == 'openalex512k-fresh-scalar-witness-plan-v3'
    assert plan['dataset_id'] == 'openalex-denseon' and plan['training_rows'] == 524288
    implementation = plan['witness_implementation']
    assert binding(implementation['path']) == {k: implementation[k] for k in ('path', 'sha256')}
    assert implementation['sha256'] == '61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c'
    checked = {}
    for item in plan['bound_input_files']:
        assert Path(item['path']).stat().st_size == item['bytes']
        assert sha(item['path']) == item['sha256']
        checked[item['path']] = item['sha256']
    assert len(checked) == plan['bound_input_file_count'] == 67
    mp = root / 'datasets/openalex-denseon/roles-rowwise-v1/manifest.json'
    assert sha(mp) == '3b39e81b51d4bcbdacb93b4d78c198010bdb066f487f096677a826885675fdec'
    manifest = read(mp)
    def ids(role):
        p = mp.parent / manifest['role_id_arrays'][role]
        assert sha(p) == manifest['role_id_sha256'][role]
        return np.load(p, mmap_mode='r', allow_pickle=False)
    seen, jobs = set(), []
    for entry in plan['jobs']:
        item = entry['job_spec']
        assert sha(item['path']) == item['sha256']
        spec = read(item['path'])
        assert spec['threads'] == spec['memory_gib'] == 1 and spec['seconds'] == 600
        assert not spec['gpu'] and not spec['is_fit'] and spec['env'] == {}
        assert spec['disk_gib'] == .05
        a = spec['argv']
        assert a[:3] == ['/home/enjalot/code/latent-basemap/.venv/bin/python', '-m',
                         'experiments.benchmark_20261019.exact_map_rank_witness']
        flags = ['--summary', '--query-map', '--reference-map', '--query-ids',
                 '--reference-ids', '--truth-dir', '--out']
        assert a[3::2] == flags
        args = dict(zip(flags, a[4::2], strict=True))
        assert args['--summary'] == entry['summary']['path']
        assert sha(args['--summary']) == entry['summary']['sha256']
        summary = read(args['--summary'])
        identity = summary['comparison_identity']
        key = (entry['method'], entry['query_role'], entry['source_reference_panel'])
        assert key not in seen
        seen.add(key)
        assert identity['method'] == key[0] and identity['query_role'] == key[1]
        assert identity['reference_panel'] == key[2]
        assert identity['training_rows'] == 524288 and identity['map_dimensions'] == 2
        user = summary['identity']['config']['user']
        assert user['dataset_id'] == 'openalex-denseon'
        inputs = summary['identity']['input_sha256']
        for flag, kind in [('--query-map', 'query'), ('--reference-map', 'reference')]:
            assert checked[args[flag]] == inputs[args[flag]] == user['coordinate_sha256'][kind]
        for flag in ('--query-ids', '--reference-ids'):
            assert checked[args[flag]] == inputs[args[flag]]
        assert args['--truth-dir'] == summary['truth_dir']
        for name in ('offsets.i64.npy', 'ids.i64.npy'):
            p = str(Path(args['--truth-dir']) / name)
            assert checked[p] == summary['identity']['truth_artifact_sha256'][p]
        qids = np.load(args['--query-ids'], allow_pickle=False)
        expected_q = ids('dev_queries') if key[1] == 'dev_queries' else ids('train_512k')[:4096]
        assert np.array_equal(qids, expected_q) and qids.shape == (4096,)
        roles = {'ref-train-512k': ['train_512k'], 'ref-heldout': ['ref_heldout'],
                 '3x-train-512k': ['train_512k', 'proj_1m']}[key[2]]
        source_roles = summary['source_role_identity']['reference_roles']
        assert [r['role'] for r in source_roles] == roles
        expected_r = np.concatenate([ids(role) for role in roles])
        rids = np.load(args['--reference-ids'], allow_pickle=False)
        assert np.array_equal(rids, expected_r)
        assert len(rids) == identity['reference_count']
        for flag, rows in [('--query-map', 4096), ('--reference-map', len(rids))]:
            values = np.load(args[flag], mmap_mode='r', allow_pickle=False)
            assert values.shape == (rows, 2) and values.dtype == np.float32
            assert np.isfinite(values).all()
        assert args['--out'] == entry['output'] and spec['expected_outputs'] == [entry['output']]
        assert not Path(entry['output']).exists()
        assert not (root / 'jobs' / spec['id']).exists()
        jobs.append({'job_spec': binding(item['path']), 'summary': binding(args['--summary']),
                     'method': key[0], 'query_role': key[1], 'panel': key[2],
                     'output': entry['output']})
    assert seen == {(m, q, r) for m in ('N2', 'U2-d')
                    for q in ('dev_queries', 'fitted_train_prefix4096')
                    for r in ('ref-train-512k', 'ref-heldout', '3x-train-512k')}
    result = {'schema': 'benchmark-oa512-fresh-witness-manager-admission-v1',
              'status': 'admitted', 'failures': [], 'reviewed_utc': datetime.now(timezone.utc).isoformat(),
              'plan': binding(plan_path), 'reviewer': binding(__file__), 'jobs': jobs,
              'checked_files': checked, 'execution_policy': 'sequential in data_roles 2CPU/1GiB pool',
              'source_vectors_or_sealed_values_read': False}
    write(output, result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'plan', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    a = p.parse_args()
    result = review(a.root, a.plan, a.output)
    print(result['status'], len(result['jobs']))
