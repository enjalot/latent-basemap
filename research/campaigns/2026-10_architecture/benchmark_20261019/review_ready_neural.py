"""Manager admission checks for full-dose frozen parametric fit jobs.

Reads public role metadata, qualified graph artifacts and source code. It does
not load source vectors or execute a model. Completed fits require a separate
saved-artifact review before any sealed-test operation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

FREEZE_SHA = '794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def binding(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def read(path):
    return json.loads(Path(path).read_text())


def checked(item):
    assert binding(item['path']) == item, item
    return read(item['path'])


def execution(root, output):
    matches = []
    for path in (root / 'jobs').glob('*/receipt.json'):
        try:
            job = read(path)
        except json.JSONDecodeError:
            continue
        if str(output) in job.get('expected_outputs', []) and job.get('status') == 'complete':
            assert job['returncode'] == 0
            matches.append(path)
    assert len(matches) == 1, (output, matches)
    return binding(matches[0])


def review(root, job_path, audit_path, freeze):
    job = read(job_path)
    assert job['gpu'] and job['is_fit'] and job['threads'] == 4
    assert 0 < job['memory_gib'] <= 32 and 0 < job['disk_gib'] <= 4
    assert 0 < job['seconds'] <= 10800
    assert Path(job['argv'][1]).name == 'parametric_fit.py' and len(job['argv']) == 3
    p = Path(job['argv'][2]); cfg = read(p); base = read(p.parent / 'N2.json')
    # A qualified graph retry may require new edge paths and a fresh fit output.
    # Every replacement payload is bound below; all recipe/role fields remain exact.
    operational_paths = {'output_dir', 'edges_path', 'edges_receipt_path'}
    extra = {'expected_horizon_updates', 'upstream_artifacts'}
    assert {k: v for k, v in cfg.items() if k not in extra | operational_paths} == {
        k: v for k, v in base.items() if k not in operational_paths}
    path_changes = {k: {'template': base[k], 'ready': cfg[k]} for k in operational_paths
                    if cfg[k] != base[k]}
    assert cfg['seed'] == 42 and cfg['torch_threads'] == 4
    assert cfg['inference_batch_size'] == 8192
    assert not Path(cfg['output_dir']).exists()
    assert job['expected_outputs'] == [str(Path(cfg['output_dir']) / 'fit_receipt.json')]
    mp = Path(cfg['role_manifest_path']); manifest = read(mp); audit = read(audit_path)
    assert sha(mp) == cfg['role_manifest_sha256'] == audit['manifest_sha256']
    assert audit['status'] == 'passed' and audit['failures'] == []
    assert cfg['source_manifest_id'] == cfg['role_manifest_id'] == manifest['manifest_id']
    n = cfg['roles']['train']['rows']; dimension = cfg['dimension']; method = 'N' + str(dimension)
    assert {'dataset': manifest['dataset_id'], 'method': method, 'training_size': n} in freeze['cells']
    assert dimension == 2 and n in (524288, 2000000)
    size = {524288: '512k', 2000000: '2m'}[n]
    expected = {'train': ('train_' + size, n), 'dev_queries': ('dev_queries', 4096),
                'ref_heldout': ('ref_heldout', 1000000),
                'projection': ('proj_1m' if n == 524288 else 'proj_4m', 2 * n)}
    assert set(cfg['roles']) == set(expected)
    for alias, (role, count) in expected.items():
        spec = cfg['roles'][alias]
        assert spec['manifest_role'] == role and spec['rows'] == manifest['role_sizes'][role] == count
        for flag, section, hashes in [('ids', 'role_id_arrays', 'role_id_sha256'),
                                     ('store_rows', 'role_arrays', 'role_array_sha256')]:
            path = Path(manifest[section][role]); path = path if path.is_absolute() else mp.parent / path
            assert Path(spec[flag]).resolve() == path.resolve()
            assert sha(path) == manifest[hashes][role]
            arr = np.load(path, mmap_mode='r', allow_pickle=False)
            assert arr.shape == (count,) and arr.dtype.kind in 'iu'
    upstream = {k.removesuffix('_receipt'): v for k, v in cfg['upstream_artifacts'].items()}
    assert set(upstream) == {'gather', 'graph', 'fuzzy'}
    gather, graph, fuzzy = [checked(upstream[k]) for k in ('gather', 'graph', 'fuzzy')]
    assert gather['status'] == graph['status'] == fuzzy['status'] == 'complete'
    assert gather['rows'] == graph['rows'] == fuzzy['rows'] == n
    assert gather['role_manifest_id'] == graph['source_manifest_id'] == fuzzy['source_manifest_id'] == manifest['manifest_id']
    assert gather['role_manifest_sha256'] == sha(mp) and gather['output_cast'] == 'none'
    store = cfg['inputs']['source_vector_store_manifest']
    assert store['dtype'] == gather['source_dtype']
    assert store['shape'] == gather['source_vector_store_identity']['source_vector_shape']
    for kind in ('vector_manifest', 'vector_receipt'):
        assert store[kind + '_path'] == cfg['source_vector_store_identity'][kind + '_path']
        assert store[kind + '_path'] == manifest['source'][kind + '_path']
        assert sha(store[kind + '_path']) == store[kind + '_sha256'] == cfg['source_vector_store_identity'][kind + '_sha256']
    assert gather['role_identity'] == graph['role_identity'] == fuzzy['role_identity']
    assert graph['gather_receipt']['sha256'] == upstream['gather']['sha256']
    assert graph['source_vectors']['sha256'] == gather['output']['sha256']
    assert sha(gather['output']['path']) == gather['output']['sha256']
    assert fuzzy['graph_receipt_sha256'] == upstream['graph']['sha256']
    assert binding(cfg['edges_receipt_path']) == upstream['fuzzy']
    assert Path(cfg['edges_path']).resolve() == Path(fuzzy['edges']['path']).resolve()
    assert sha(cfg['edges_path']) == fuzzy['edges']['sha256']
    for item in graph['artifacts'].values():
        assert sha(item['path']) == item['sha256']
    qa = graph['exact_sample_audit']
    assert graph['k'] == 15 and qa['queries'] == 256 and qa['gate']['passed'] is True
    assert qa['mean_recall_at_15'] >= .95 and qa['p10_recall_at_15'] >= .9
    assert fuzzy['source_nonself_k'] == 15 and fuzzy['n_neighbors'] == 16 and fuzzy['seed'] == 42
    updates = round(4 * .6782 * fuzzy['edge_count'] / round(8192 * .05))
    assert updates == cfg['expected_horizon_updates']
    return {'dataset': manifest['dataset_id'], 'method': method, 'training_rows': n,
            'scheduler_spec': binding(job_path), 'fit_spec': binding(p), 'role_audit': binding(audit_path),
            'manifest': binding(mp), 'upstream_artifacts': upstream,
            'upstream_executions': {k: execution(root, Path(v['path'])) for k, v in upstream.items()},
            'full_successful_updates': updates, 'directed_edges': fuzzy['edge_count'],
            'unchanged_template_except_horizon_and_upstream_hashes': not path_changes,
            'reviewed_operational_path_changes': path_changes,
            'reserved_host_gib': job['memory_gib'], 'watchdog_seconds': job['seconds']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); freeze_path = args.root / 'registrations/evaluation-freeze-v1.json'
    assert sha(freeze_path) == FREEZE_SHA
    freeze = read(freeze_path)
    for item in freeze['recipe_sources']:
        assert binding(item['path']) == item
    request = read(args.request)
    result = {'schema': 'manager-parametric-ready-admission-v1', 'status': 'admitted',
              'issued_by': '/root', 'issued_utc': datetime.now(timezone.utc).isoformat(),
              'request': binding(args.request), 'freeze': binding(freeze_path),
              'reviewer': binding(__file__), 'source_vector_values_loaded': False,
              'gathered_vector_bytes_hashed': True, 'test_values_read': False,
              'cells': [review(args.root, Path(x['job']), Path(x['role_audit']), freeze) for x in request['cells']],
              'resource_policy': 'One GPU job; aggregate24 CPU threads and88GiB host reservation; host available20GiB minimum; scheduler disk/GPU-hour/fit-deadline checks mandatory.',
              'post_fit_review_required': True}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'output': str(args.output), 'sha256': sha(args.output), 'status': 'admitted'}))


if __name__ == '__main__':
    main()
