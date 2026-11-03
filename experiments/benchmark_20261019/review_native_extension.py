"""Manager admission for registered OpenAlex native extensions and exact gathers."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .native_fit import audit_spec_contract, validate_graph_role_binding
from .publish_first_test_gate import binding, read, sha, write
from .review_ready_neural import execution


FREEZE = '794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
RUNNER = '3c6f66ce30f4954e8eac3f1e08fb7024a537e76bd59550491e1149e219d8c99a'
GATHER = 'fa6386de1462229e338f1c79ff6145dba9f962997277f9ab357f27be00c32cc7'


def review(root, request):
    repo = Path(__file__).resolve().parents[2]
    job_path = Path(request['job']); job = read(job_path)
    spec_path = Path(job['argv'][2]); cfg = read(spec_path)
    template_path = Path(request['template']); template = read(template_path)
    assert len(job['argv']) == 3
    assert job['argv'][0] == str(repo / '.venv/bin/python')
    assert job['threads'] == 4 and job['environment_role'] == 'native_torch'
    assert not job.get('env')
    freeze_path = root / 'registrations/evaluation-freeze-v1.json'
    assert sha(freeze_path) == FREEZE
    freeze = read(freeze_path)
    for item in freeze['recipe_sources']:
        assert sha(item['path']) == item['sha256']
    mp = Path(cfg['role_manifest_path']); manifest = read(mp)
    ap = Path(request['role_audit']); audit = read(ap)
    assert manifest['dataset_id'] == 'openalex-denseon'
    assert audit['status'] == 'passed' and not audit['failures']
    assert sha(mp) == audit['manifest_sha256'] == cfg['role_manifest_sha256']
    assert cfg['role_manifest_id'] == manifest['manifest_id'] == audit['manifest_id']
    n = cfg['roles']['train']['rows']
    assert n in (2000000, 4000000)
    train_role = {2000000: 'train_2m', 4000000: 'train_4m'}[n]
    contract = audit_spec_contract(cfg)
    assert contract['source_vector_shape'] == manifest['source']['shape']
    assert set(cfg['roles']) == ({'train'} if request['kind'] == 'gather' else
                                {'train', 'projection', 'dev_queries', 'ref_heldout'})
    expected_roles = {'train': (train_role, n), 'projection': ('proj_4m' if n == 2000000 else 'proj_8m', 2*n),
                      'dev_queries': ('dev_queries', 4096), 'ref_heldout': ('ref_heldout', 1000000)}
    for alias, item in cfg['roles'].items():
        role, count = expected_roles[alias]
        assert item['manifest_role'] == role and item['rows'] == manifest['role_sizes'][role] == count
        for key, section, hashes in [('ids', 'role_id_arrays', 'role_id_sha256'),
                                    ('store_rows', 'role_arrays', 'role_array_sha256')]:
            path = (mp.parent / manifest[section][role]).resolve()
            assert Path(item[key]).resolve() == path and sha(path) == manifest[hashes][role]
            values = np.load(path, mmap_mode='r', allow_pickle=False)
            assert values.shape == (count,) and values.dtype.kind in 'iu'
    result = {'kind': request['kind'], 'job': binding(job_path), 'spec': binding(spec_path),
              'template': binding(template_path), 'manifest': binding(mp), 'role_audit': binding(ap),
              'freeze': binding(freeze_path), 'role_contract': contract}
    if request['kind'] == 'gather':
        assert n == 4000000 and cfg['role_name'] == train_role
        assert job['argv'][1] == str(repo / 'experiments/benchmark_20261019/gather_role.py')
        assert sha(job['argv'][1]) == GATHER
        assert job['gpu'] is False and job['is_fit'] is False
        assert (job['memory_gib'], job['disk_gib'], job['seconds']) == (12, 8, 1800)
        assert {k: v for k, v in cfg.items() if k not in ('output_path', 'receipt_path')} == {
            k: v for k, v in template.items() if k not in ('output_path', 'receipt_path')}
        assert cfg['batch_rows'] == 1024 and 'output_dtype' not in cfg
        assert job['expected_outputs'] == [cfg['receipt_path']]
        for key in ('output_path', 'receipt_path'):
            assert Path(cfg[key]).is_relative_to(root) and not Path(cfg[key]).exists()
        assert {'dataset': manifest['dataset_id'], 'method': 'N2', 'training_size': n} in freeze['cells']
        result.update(expected_vector_bytes=n*768*2+128, graph_requires_separate_admission=True)
        return result

    assert request['kind'] == 'fit'
    assert job['argv'][1] == str(repo / 'experiments/benchmark_20261019/native_fit.py')
    assert sha(job['argv'][1]) == RUNNER
    assert job['gpu'] is True and job['is_fit'] is True and job['disk_gib'] == 4
    dim = cfg['dimension']; method = cfg['dataset'].rsplit('-', 1)[-1]
    assert (n, dim, method) in ((2000000, 3, 'N3'), (4000000, 2, 'N2'))
    assert {'dataset': manifest['dataset_id'], 'method': method, 'training_size': n} in freeze['cells']
    assert (job['memory_gib'], job['seconds']) == ((20, 2400) if n == 2000000 else (24, 3600))
    # The frozen template may only reroute artifacts; recipe and dataset label remain exact.
    expected = dict(template, output_dir=cfg['output_dir'])
    if n == 4000000:
        expected['gather_receipt_path'] = cfg['gather_receipt_path']
        expected['inputs'] = dict(template['inputs'], train_vectors=cfg['inputs']['train_vectors'])
        expected['graph'] = cfg['graph']
    assert cfg == expected
    prior_path = root / 'reports/openalex-rowwise2m-N2-manager-fit-review-v1.json'
    prior = read(prior_path)
    assert prior['status'] == 'passed' and not prior['failures']
    assert binding(prior['fit_spec']['path']) == prior['fit_spec']
    baseline = read(prior['fit_spec']['path'])
    routed = {'dataset', 'dimension', 'roles', 'inputs', 'output_dir', 'graph', 'gather_receipt_path', 'updates'}
    assert {k: v for k, v in cfg.items() if k not in routed} == {
        k: v for k, v in baseline.items() if k not in routed}
    assert cfg['inputs']['source_vector_store'] == baseline['inputs']['source_vector_store']
    assert cfg['updates'] == round(15000*n/2000000) and cfg['torch_threads'] == 4
    assert not Path(cfg['output_dir']).exists()
    assert job['expected_outputs'] == [str(Path(cfg['output_dir']) / 'complete.json')]
    gp = Path(cfg['gather_receipt_path']); gather = read(gp)
    graph_path = Path(cfg['graph']['directory']) / 'graph_receipt.json'; graph = read(graph_path)
    assert gather['status'] == graph['status'] == 'complete' and gather['rows'] == graph['rows'] == n
    assert gather['role_manifest_id'] == graph['source_manifest_id'] == manifest['manifest_id']
    assert gather['output_cast'] == 'none'
    assert {k: graph['gather_receipt'][k] for k in ('path', 'sha256')} == binding(gp)
    assert graph['gather_receipt']['output_sha256'] == gather['output']['sha256']
    assert gather['role_identity'] == graph['role_identity']
    assert Path(cfg['inputs']['train_vectors']).resolve() == Path(gather['output']['path']).resolve()
    assert sha(gather['output']['path']) == gather['output']['sha256'] == graph['source_vectors']['sha256']
    vectors = np.load(gather['output']['path'], mmap_mode='r', allow_pickle=False)
    assert vectors.shape == (n, 768) and vectors.dtype == np.dtype('<f2')
    validate_graph_role_binding(graph, role_manifest_id=manifest['manifest_id'],
        train_ids_manifest_sha256=manifest['role_id_sha256'][train_role],
        train_store_rows_manifest_sha256=manifest['role_array_sha256'][train_role])
    qa = graph['exact_sample_audit']
    assert graph['k'] == 15 and qa['queries'] == 256 and qa['gate']['passed']
    assert qa['mean_recall_at_15'] >= .95 and qa['p10_recall_at_15'] >= .9
    for item in graph['artifacts'].values():
        assert sha(item['path']) == item['sha256']
    result.update(prior_same_recipe_review=binding(prior_path), successful_updates_required=cfg['updates'],
                  gather=binding(gp), graph=binding(graph_path),
                  gather_execution=execution(root, gp), graph_execution=execution(root, graph_path))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'request', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args(); assert not args.output.exists()
    result = {'schema': 'manager-native-extension-admission-v1', 'status': 'admitted', 'failures': [],
              'reviewed_utc': datetime.now(timezone.utc).isoformat(), 'request': binding(args.request),
              'reviewer': binding(__file__), 'source_values_read': 'gathered payload hashes only',
              'sealed_test_values_read': False, 'cells': [review(args.root, x) for x in read(args.request)['cells']]}
    write(args.output, result)
    print(json.dumps({'status': result['status'], 'output': binding(args.output)}))
