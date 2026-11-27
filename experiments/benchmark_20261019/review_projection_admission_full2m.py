"""Bind public UMAP insertion jobs to accepted fits and qualified source searches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .publish_first_test_gate import binding, read, sha, write


def check_search_execution(root, receipt, receipt_path, repo, freeze):
    """Check the retained execution of the original source-search producer."""
    identifier = receipt['gpu_lease_controller_id'].removeprefix('benchmark-')
    job_path = root / 'jobs' / identifier / 'receipt.json'
    job, spec = read(job_path), read(job_path.parent / 'spec.json')
    assert job['id'] == identifier and job['status'] == 'complete' and job['returncode'] == 0
    assert job['spec_sha256'] == hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    assert spec['gpu'] is True and spec['is_fit'] is False
    assert str(receipt_path) in spec['expected_outputs'] == job['expected_outputs']
    assert job['wall_seconds'] <= spec['seconds']
    assert job['peak_sampled_rss_bytes'] <= spec['memory_gib'] * 1024**3
    dependencies = {x['path']: x['sha256'] for x in freeze['recipe_sources']}
    dependencies.update({str(repo / 'experiments/benchmark_20261019' / name): digest for name, digest in {
        'projection_search.py': 'b1445c3fbc489717dfaab62972ce2d1accefd1d74378ff8c723581415fca75aa',
        'source_store.py': '798c49eee512340a25e81c23676a60be2cff1c1eaf2ff2994552a4a17068a295',
        'native_fit.py': '3c6f66ce30f4954e8eac3f1e08fb7024a537e76bd59550491e1149e219d8c99a',
    }.items()})
    wrapper_evidence = None
    if '-m' in spec['argv'] and 'verified_read_cache' in spec['argv'][2]:
        packet_path = Path(spec['argv'][-1]); packet = read(packet_path)
        wr_path = receipt_path.parent/'wrapper_receipt.json'; wr = read(wr_path)
        assert wr['status'] == wr['producer_status'] == 'complete'
        assert wr['wrapper_spec'] == binding(packet_path)
        assert wr['producer']['search_receipt_path'] == str(receipt_path)
        assert wr['producer']['search_receipt_sha256'] == sha(receipt_path)
        assert binding(wr['producer']['spec_path']) == {'path': packet['producer_spec']['path'], 'sha256': packet['producer_spec']['sha256']}
        producer_spec = read(wr['producer']['spec_path'])
        assert sha(packet['producer_spec']['derived_from_path']) == packet['producer_spec']['derived_from_sha256']
        base = read(packet['producer_spec']['derived_from_path'])
        assert producer_spec == dict(base, output_dir=str(receipt_path.parent))
        assert spec['argv'][0] == '/data/latent-basemap/cuml-env/bin/python'
        assert wr['source_calls']['open_calls'] == 2
        assert wr['source_calls']['requested_rows'] == sum(receipt['query_rows'].values()) + 3*128
        assert wr['source_calls']['read_calls'] == sum((n+127)//128 for n in receipt['query_rows'].values()) + 3*128
        if wr['schema'].endswith('-v1'):
            ap = root/'reports/dino512-verified-read-cache-manager-admission-v2.json'
            ar = read(ap)
            assert packet['implementation']['sha256'] == '17b8b77b77b574ac68a00cc6903e8daa41fdc97ed24314faa39b426b85844cac'
            assert wr['cache_wrapper'] == packet['implementation']
            assert wr['stage_receipt'] == packet['stage_receipt'] == ar['stage_receipt']
            records = [packet['implementation'], packet['source_store_implementation'], packet['producer']]
            records.append({'path': wr['cache_consumer']['implementation_path'], 'sha256': wr['cache_consumer']['implementation_sha256']})
            for role in wr['cache_role_bindings'].values():
                for name in ('vectors', 'row_digests', 'selector', 'stable_ids'):
                    assert sha(role[name+'_path']) == role[name+'_sha256']
        else:
            assert wr['schema'].endswith('-v2')
            assert packet.get('schema') == 'benchmark-verified-read-cache-wrapper-v2'
            assert wr['wrapper_implementation'] == packet['implementation']
            records = [packet[k] for k in ('implementation', 'cache_facade', 'cache_verifier', 'source_store_implementation', 'producer')]
            if packet['role_manifest']['path'].endswith('/monet-dino-full/roles-paired-assignment-rowwise-v3/manifest.json'):
                # Full DINO 2M compatibility branch: select the exact admitted v2 wrapper
                # packet and confirm the manager checked its real consumer contract.
                ap = root/'reports/full-dino2m-cache-consumer-manager-admission-v1.json'
                ar = read(ap)
                assert ar['schema'] == 'manager-full-dino2m-cache-consumer-admission-v1'
                assert ar['status'] == 'admitted' and not ar['failures']
                assert ar['actual_consumer_verifier_passed'] is True
                assert ar['wrapper'] == binding(packet_path)
                assert ar['job'] == binding(root/'jobs/specs/full-dino2m-public-source-search-v2/public-search-cache-v2.job.json')
                assert packet['schema'] == 'benchmark-verified-read-cache-wrapper-v2'
                assert packet['cache']['manager_review_path'] == ar['cache_admission']['path']
                assert packet['cache']['manager_review_sha256'] == ar['cache_admission']['sha256']
            else:
                # Existing MiniLM v2 protocol checks are intentionally preserved.
                ap = root/'reports/minilm512-v2-verified-read-cache-manager-admission-v1.json'
                ar = read(ap)
                assert ar['job'] == binding(root/'jobs/specs/minilm-mix-rowwise-v5-512k-v2-verified-read-cache-search.job.json')
                assert packet['implementation']['sha256'] == '8c43cf8101363e2a3c6f6d2f360d14b471ec8ceb1175c2216396be9b1f4e06fd'
        assert ar['status'] == 'admitted' and not ar['failures']
        if ar.get('schema') == 'manager-full-dino2m-cache-consumer-admission-v1':
            assert ar['wrapper'] == binding(packet_path)
        else:
            assert ar['packet'] == binding(packet_path)
        for item in records:
            assert sha(item['path']) == item['sha256']
            dependencies[item['path']] = item['sha256']
        wrapper_evidence = {'wrapper_receipt': binding(wr_path), 'admission': binding(ap),
                            'source_calls': wr['source_calls'], 'producer_spec': binding(wr['producer']['spec_path'])}
    for key in ('source_snapshot_before', 'source_snapshot_after'):
        snapshot = read(job[key]['path'])
        assert hashlib.sha256(json.dumps(snapshot['files'], sort_keys=True).encode()).hexdigest() == job[key]['identity_sha256']
        for path, digest in dependencies.items():
            assert sha(path) == digest == snapshot['files'][str(Path(path).relative_to(repo))]
            assert sha(root / 'code/objects' / digest) == digest
    config = receipt['search_config']
    assert config['candidate_count'] == 128 and config['itopk_size'] == 256
    assert config['search_width'] == 8 and config['query_batch_rows'] == 128
    assert config['index_params'] == {'build_algo': 2, 'graph_degree': 64,
                                       'intermediate_graph_degree': 128, 'nn_descent_niter': 20}
    return {'job': binding(job_path), 'unchanged_dependencies': dependencies,
            'other_source_changes': job['source_files_changed_during_job'], 'wrapper': wrapper_evidence}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--spec', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--retry-evidence', type=Path)
    p.add_argument('--watchdog-evidence', type=Path)
    a = p.parse_args()
    assert not a.output.exists()
    repo = Path(__file__).resolve().parents[2]
    freeze_path = a.root/'registrations/evaluation-freeze-v1.json'
    assert sha(freeze_path) == '794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    freeze = read(freeze_path)
    for item in freeze['recipe_sources']:
        assert binding(item['path']) == item
    result = []
    for jp in a.spec:
        job = read(jp)
        assert len(job['argv']) == 3
        assert job['argv'][:2] == ['/data/latent-basemap/umap06dev-env/bin/python',
                                   str(repo/'experiments/benchmark_20261019/projection_only.py')]
        assert job['threads'] == 4 and job['disk_gib'] <= 1
        assert job['gpu'] is False and job['is_fit'] is False and not job.get('env')
        sp = Path(job['argv'][2]); spec = read(sp)
        out = Path(spec['output_dir'])
        assert not out.exists() and out.resolve().is_relative_to(a.root.resolve())
        assert job['expected_outputs'] == [str(out/'receipt.json')]
        assert spec['projection_batch_size'] == 128 and spec['projection_threads'] == 4
        for key in ('fit_review', 'fit_graph', 'role_manifest', 'role_audit', 'source_search_receipt'):
            assert sha(spec[key]['path']) == spec[key]['sha256']
        review = read(spec['fit_review']['path']); fit = read(spec['fit_receipt_path'])
        manifest = read(spec['role_manifest']['path']); audit = read(spec['role_audit']['path'])
        assert audit['status'] == review['status'] == 'passed' and not audit['failures'] and not review['failures']
        assert fit['status'] == 'complete'
        assert binding(spec['fit_receipt_path']) == review['fit_receipt']
        assert review['fit_receipt']['sha256'] == spec['fit_receipt_sha256']
        assert review['role_audit'] == spec['role_audit']
        assert audit['manifest_sha256'] == spec['role_manifest']['sha256'] == fit['role_manifest_sha256']
        assert audit['manifest_id'] == manifest['manifest_id'] == fit['role_manifest_id']
        assert review['method'] == spec['method'] == fit['method']
        n = fit['training_size']; method = fit['method']
        assert n in (524288, 2000000)
        assert job['memory_gib'] == (12 if n == 2000000 else 8)
        if job['seconds'] > (4800 if n == 2000000 else 2400) and a.watchdog_evidence:
            # A new same-size job can use the observed timeout of a peer job
            # without first repeating that timeout. This changes a resource
            # ceiling only; the frozen fit and insertion checks below remain.
            assert not a.retry_evidence
            assert (n, method, job['seconds']) == (2000000, 'U2-n60', 7200)
            evidence = read(a.watchdog_evidence)
            assert binding(jp) in evidence['target_jobs']
            for key in ('basis_timeout', 'basis_retry_admission'):
                assert binding(evidence[key]['path']) == evidence[key]
            assert evidence['basis_timeout']['sha256'] == 'ed30daf3aeeb9983f564c9accdfad59c021fe760f9f20d74044f3bd4e03f0f85'
            failed = read(evidence['basis_timeout']['path'])
            old_job = read(Path(evidence['basis_timeout']['path']).parent/'spec.json')
            assert failed['status'] == 'failed' and failed['returncode'] == 124
            assert failed['spec_sha256'] == hashlib.sha256(json.dumps(old_job, sort_keys=True).encode()).hexdigest()
            assert old_job['seconds'] == 4800 and old_job['threads'] == 4 and old_job['memory_gib'] == 12
            prior = read(evidence['basis_retry_admission']['path'])
            assert prior['status'] == 'admitted' and not prior['failures']
            assert len(prior['cells']) == 1
            peer = prior['cells'][0]
            assert (peer['dataset'], peer['training_size'], peer['method']) == ('openalex-denseon', n, method)
            assert binding(peer['config']['path']) == peer['config']
            peer_cfg = read(peer['config']['path'])
            assert sha(peer_cfg['fit_receipt_path']) == peer_cfg['fit_receipt_sha256']
            peer_fit = read(peer_cfg['fit_receipt_path'])
            assert fit['parameters'] == peer_fit['parameters']
            assert set(spec['projections']) == set(peer_cfg['projections'])
            peer_search = read(peer['source_search']['path'])
            assert binding(peer['source_search']['path']) == peer['source_search']
            target_search = read(spec['source_search_receipt']['path'])
            for role in spec['projections']:
                assert target_search['query_results'][role]['query_rows'] == peer_search['query_results'][role]['query_rows']
        elif job['seconds'] > (4800 if n == 2000000 else 2400):
            assert a.retry_evidence and len(a.spec) == 1
            assert (manifest['dataset_id'], n, method, job['seconds']) == ('openalex-denseon', 2000000, 'U2-n60', 7200)
            retry = read(a.retry_evidence); delta = retry['change_audit']
            original = a.root/'reports/openalex2m-umap-public-insertion-manager-admission-v1.json'
            assert sha(original) == 'bc06786ee8b96fa712abb05dbed0d03fdbaf0d73089f852a08aa088429006bb2'
            admitted = next(c for c in read(original)['cells'] if c['method'] == method)
            old_job = read(delta['job_base_path']); old_cfg = read(delta['cfg_base_path'])
            assert binding(admitted['job']['path']) == admitted['job']
            assert binding(delta['cfg_base_path']) == admitted['config']
            assert read(admitted['job']['path']) == old_job
            assert sha(delta['job_base_path']) == delta['job_base_sha256'] == admitted['job']['sha256']
            failed = retry['failed_execution']; failed_path = Path(failed['scheduler_receipt_path'])
            assert sha(failed_path) == failed['scheduler_receipt_sha256']
            failed_job = read(failed_path)
            assert failed_job['status'] == 'failed' and failed_job['returncode'] == 124
            assert failed_job['id'] == old_job['id'] and old_job['seconds'] == 4800
            assert failed_job['spec_sha256'] == hashlib.sha256(json.dumps(old_job, sort_keys=True).encode()).hexdigest()
            assert not Path(old_job['expected_outputs'][0]).exists()
            assert binding(jp) == {'path': delta['job_new_path'], 'sha256': delta['job_new_sha256']}
            assert binding(sp) == {'path': delta['cfg_new_path'], 'sha256': delta['cfg_new_sha256']}
            assert spec == dict(old_cfg, output_dir=str(out)) and out != Path(old_cfg['output_dir'])
            expected_job = dict(old_job, id=job['id'], argv=job['argv'], seconds=7200,
                                expected_outputs=[str(out/'receipt.json')])
            assert job == expected_job and job['id'] != old_job['id']
            assert job['argv'][:2] == old_job['argv'][:2]
        if n == 2000000:
            assert binding(spec['fit_runtime_review']['path']) == spec['fit_runtime_review']
            runtime = read(spec['fit_runtime_review']['path'])
            assert runtime['status'] == 'passed' and not runtime['failures']
            assert runtime['training_rows'] == n and runtime['method'] == method
            assert runtime['dataset'] == manifest['dataset_id']
            assert runtime['fit_review'] == spec['fit_review']
        assert {'dataset': manifest['dataset_id'], 'method': method, 'training_size': n} in freeze['cells']
        fs = read(fit['config_path'])
        assert sha(fit['config_path']) == spec['fit_spec_file_sha256']
        assert hashlib.sha256(json.dumps(fs, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest() == fit['config_sha256']
        assert spec['fit_graph'] == {'path': fit['graph_receipt_path'], 'sha256': fit['graph_receipt_sha256']}
        for value in fit['input_artifacts'].values():
            assert sha(value['path']) == value['sha256']
        train = fit['coordinates']['train']; assert sha(train['path']) == train['sha256']
        xy = np.load(train['path'], mmap_mode='r', allow_pickle=False)
        assert xy.dtype == np.float32 and xy.shape == (n, fit['parameters']['dimension']) and np.isfinite(xy).all()
        assert hashlib.sha256(xy.tobytes()).hexdigest() == spec['train_coordinate_content_sha256']
        sr = read(spec['source_search_receipt']['path'])
        execution = check_search_execution(a.root, sr, Path(spec['source_search_receipt']['path']), repo, freeze)
        assert sr['status'] == 'complete' and sr['role_manifest_id'] == manifest['manifest_id']
        assert sr['role_manifest_sha256'] == spec['role_manifest']['sha256'] and sr['reference_rows'] == n
        assert sr['reference_identity']['ids_sha256'] == sha(fs['roles']['train']['ids'])
        assert set(spec['projections']) == {'dev_queries', 'ref_heldout', 'projection'}
        for role, val in spec['projections'].items():
            assert set(val) == {'nearest_indices', 'cosine_similarities', 'search_receipt_path', 'search_receipt_sha256'}
            assert val['search_receipt_path'] == spec['source_search_receipt']['path']
            assert val['search_receipt_sha256'] == spec['source_search_receipt']['sha256']
            record = sr['query_results'][role]; qual = record['exact_sample_audit']
            assert qual['gate']['passed'] and qual['queries'] == 128
            assert qual['mean_recall_at_15'] >= .95 and qual['p10_recall_at_15'] >= .9
            assert record['query_rows'] == fs['roles'][role]['rows']
            assert record['query_identity']['ids_sha256'] == sha(fs['roles'][role]['ids'])
            for key in ('nearest_indices', 'cosine_similarities'):
                art = record['artifacts'][key]
                assert Path(val[key]).resolve() == Path(art['path']).resolve() and sha(val[key]) == art['sha256']
                arr = np.load(val[key], mmap_mode='r', allow_pickle=False)
                assert arr.shape == (record['query_rows'], 15)
                if key == 'nearest_indices':
                    assert arr.dtype.kind in 'iu' and arr.min() >= 0 and arr.max() < n
                else:
                    assert arr.dtype == np.float32 and np.isfinite(arr).all()
        result.append({'job': binding(jp), 'config': binding(sp), 'fit_review': spec['fit_review'],
                       'source_search': spec['source_search_receipt'], 'dataset': manifest['dataset_id'],
                       'method': method, 'training_size': n, 'search_execution': execution})
    write(a.output, {'schema': 'benchmark-manager-public-projection-admission-v1', 'status': 'admitted',
                     'retry_evidence': binding(a.retry_evidence) if a.retry_evidence else None,
                     'watchdog_evidence': binding(a.watchdog_evidence) if a.watchdog_evidence else None,
                     'failures': [], 'cells': result, 'reviewer': binding(__file__),
                     'freeze': binding(freeze_path), 'test_values_read': False,
                     'scope': 'Public insertion only; exact saved train map, all ordered role/search inputs and frozen insertion settings.'})
    print(binding(a.output))


if __name__ == '__main__':
    main()
