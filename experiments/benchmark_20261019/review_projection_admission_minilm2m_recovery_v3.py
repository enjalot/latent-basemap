"""Bind public UMAP insertion jobs to accepted fits and qualified source searches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .publish_first_test_gate import binding, read, sha, write


RESOURCE_EXCEPTION_PATH = Path(
    "/data2/latent-basemap-research/benchmark-20261019/reports/"
    "minilm-mix-2m-n60-projection-resource-exception-v2.json"
)
RESOURCE_EXCEPTION_SHA256 = "18bd0209a077d85b096fb7c7308f02643ec65286ad67f14ceff2fb7977971b49"
EXPECTED_PEERS = {
    "/data2/latent-basemap-research/benchmark-20261019/jobs/monet-dino-pca768-rowwise-2m-U2-n60-projection-only-public-v2-10800s/receipt.json": (
        "7357ab13a5e14864288979db5366e980c2a757915beb577b423f539078e08fd1",
        "/data2/latent-basemap-research/benchmark-20261019/jobs/monet-dino-pca768-rowwise-2m-U2-n60-projection-only-public-v2-10800s/spec.json",
        "5a61116678a1a5ce5cc7728920fec3d1fcc8587ccc6a0a0abf066e95ed3c04a5",
        7116.367852104828,
        661893120,
    ),
    "/data2/latent-basemap-research/benchmark-20261019/jobs/minilm-wikipedia-en-rowwise-2m-U2-n60-projection-only-v3/receipt.json": (
        "30ba283f6915d88100452c4e3813e63daace79a72df50292ad0155aa19e7f428",
        "/data2/latent-basemap-research/benchmark-20261019/jobs/minilm-wikipedia-en-rowwise-2m-U2-n60-projection-only-v3/spec.json",
        "18e9d0cf102d7770d31bcb7f49a84c8a1ec14cfea08bc096a780820e85cf0d14",
        6447.689175704494,
        722739200,
    ),
    "/data2/latent-basemap-research/benchmark-20261019/jobs/jina-fineweb-en-rowwise-2m-U2-n60-projection-only-public-v2/receipt.json": (
        "4e63352dd68d0789647eb42480c45eea2346303003084d61194590827e378ab6",
        "/data2/latent-basemap-research/benchmark-20261019/jobs/jina-fineweb-en-rowwise-2m-U2-n60-projection-only-public-v2/spec.json",
        "25e0f771ce6faff288c263372df2e880b885cca58e63aeb1c7366e589545d043",
        5834.371211356483,
        647073792,
    ),
}


def check_minilm_resource_exception(root, exception_path, job_path, config_path, job, spec, fit, manifest):
    """Allow only the root-authorized resource ceiling for this exact insertion."""
    assert len(EXPECTED_PEERS) == 3
    assert exception_path.resolve() == RESOURCE_EXCEPTION_PATH.resolve()
    assert sha(exception_path) == RESOURCE_EXCEPTION_SHA256
    exception = read(RESOURCE_EXCEPTION_PATH)
    assert exception["schema"] == "manager-exact-projection-resource-exception-v1"
    assert exception["status"] == "authorized" and exception["issued_by"] == "/root"
    assert exception["dataset"] == "minilm-mix"
    assert exception["training_rows"] == 2_000_000 and exception["method"] == "U2-n60"
    assert exception["target_job"] == binding(job_path)
    assert exception["target_config"] == binding(config_path)
    assert exception["resource_envelope"] == {
        "threads": 4, "memory_gib": 12, "seconds": 10800, "disk_gib": 1, "gpu": False
    }
    assert job["id"] == "minilm-mix-rowwise2m-U2-n60-public-projection-v2"
    assert job["seconds"] == exception["resource_envelope"]["seconds"]
    assert job["threads"] == exception["resource_envelope"]["threads"]
    assert job["memory_gib"] == exception["resource_envelope"]["memory_gib"]
    assert job["disk_gib"] == exception["resource_envelope"]["disk_gib"]
    assert job["gpu"] is False and job["is_fit"] is False
    assert spec["method"] == exception["method"]
    assert manifest["dataset_id"] == exception["dataset"]
    assert fit["training_size"] == exception["training_rows"]
    assert fit["method"] == exception["method"]

    declared = exception["measured_peers"]
    assert len(declared) == 3
    seen = set()
    peer_results = []
    for peer in declared:
        receipt_binding = peer["receipt"]
        scheduler_binding = peer["scheduler_spec"]
        expected = EXPECTED_PEERS.get(receipt_binding["path"])
        assert expected is not None and receipt_binding["path"] not in seen
        seen.add(receipt_binding["path"])
        receipt_sha, scheduler_path, scheduler_sha, wall, peak_rss = expected
        assert receipt_binding["sha256"] == receipt_sha and sha(receipt_binding["path"]) == receipt_sha
        assert scheduler_binding == {"path": scheduler_path, "sha256": scheduler_sha}
        assert sha(scheduler_path) == scheduler_sha
        peer_receipt = read(receipt_binding["path"])
        peer_spec = read(scheduler_path)
        assert peer_receipt["status"] == "complete" and peer_receipt["returncode"] == 0
        assert peer_receipt["id"] == peer_spec["id"]
        assert peer_receipt["spec_sha256"] == hashlib.sha256(
            json.dumps(peer_spec, sort_keys=True).encode()
        ).hexdigest()
        assert peer_spec["threads"] == 4 and peer_spec["memory_gib"] == 12
        assert peer_spec["gpu"] is False and peer_spec["is_fit"] is False
        assert peer["wall_seconds"] == wall == peer_receipt["wall_seconds"]
        assert peer["peak_sampled_rss_bytes"] == peak_rss == peer_receipt["peak_sampled_rss_bytes"]
        assert peer["wall_seconds"] < peer_spec["seconds"]
        peer_results.append({"receipt": receipt_binding, "scheduler_spec": scheduler_binding,
                             "wall_seconds": wall, "peak_sampled_rss_bytes": peak_rss})
    assert seen == set(EXPECTED_PEERS)
    allocation = exception["allocation"]
    assert allocation["sha256"] == "c152d1f21e9235982868397911f8d7e92e6059065a467fe7e400c4c2d7e6891b"
    assert sha(allocation["path"]) == allocation["sha256"]
    return {"exception": binding(RESOURCE_EXCEPTION_PATH), "measured_peers": peer_results,
            "resource_envelope": exception["resource_envelope"]}


def check_search_execution(root, receipt, receipt_path, repo, freeze):
    """Use the qualified exact Mini2M recovery validator, keeping its failure cost."""
    from .publish_source_search_gate_minilm2m_recovery_v1 import verify_verified_cache_execution, validate_cached_public_roles
    validator = repo/'experiments/benchmark_20261019/publish_source_search_gate_minilm2m_recovery_v1.py'
    assert sha(validator) == 'db7039f5960a9ff2d60a6314eabd554c55c15c6bf7c23696135132cf9598d24e'
    request_path = root/'jobs/drafts/minilm-mix-rowwise2m-test-source-search-request-v6.json'
    assert sha(request_path) == '7cfc66cd550f3de635135d3f69974d93022856f480aa3acd4d7d769bc8246406'
    request = read(request_path)
    assert request['base_search_receipt'] == binding(receipt_path)
    checked = {}
    evidence = verify_verified_cache_execution(root, request, checked)
    validate_cached_public_roles(read(request['base_search_spec']['path']), evidence['wrapper_receipt'])
    assert evidence['output_recovery_review'] is not None
    admission = request['verified_cache_execution']['output_recovery_admission']
    assert admission['sha256'] == '923f77a515eb4859786a28c48c0013af002e27f42081c4f5c1573f195c88f49c'
    job_path = Path(request['base_search_job']['path']); job = evidence['scheduler_receipt']
    spec = read(job_path.parent/'spec.json')
    assert spec['gpu'] is True and spec['is_fit'] is False
    assert job['wall_seconds'] <= spec['seconds']
    assert job['peak_sampled_rss_bytes'] <= spec['memory_gib'] * 1024**3
    dependencies = {x['path']: x['sha256'] for x in freeze['recipe_sources']}
    dependencies.update({str(repo/'experiments/benchmark_20261019'/name): digest for name, digest in {
        'projection_search.py': 'b1445c3fbc489717dfaab62972ce2d1accefd1d74378ff8c723581415fca75aa',
        'source_store.py': '798c49eee512340a25e81c23676a60be2cff1c1eaf2ff2994552a4a17068a295',
        'native_fit.py': '3c6f66ce30f4954e8eac3f1e08fb7024a537e76bd59550491e1149e219d8c99a',
    }.items()})
    for key in ('source_snapshot_before', 'source_snapshot_after'):
        snapshot = read(job[key]['path'])
        assert hashlib.sha256(json.dumps(snapshot['files'], sort_keys=True).encode()).hexdigest() == job[key]['identity_sha256']
        for path, digest in dependencies.items():
            assert sha(path) == digest == snapshot['files'][str(Path(path).relative_to(repo))]
            assert sha(root/'code/objects'/digest) == digest
    config = receipt['search_config']
    assert config['candidate_count'] == 128 and config['itopk_size'] == 256
    assert config['search_width'] == 8 and config['query_batch_rows'] == 128
    assert config['index_params'] == {'build_algo': 2, 'graph_degree': 64,
                                       'intermediate_graph_degree': 128, 'nn_descent_niter': 20}
    return {'job': binding(job_path), 'unchanged_dependencies': dependencies,
            'other_source_changes': job['source_files_changed_during_job'],
            'recovery_admission': admission,
            'recovery_review': request['verified_cache_execution']['output_recovery_review'],
            'verified_artifact_bindings': checked,
            'original_scheduler_status': job['status'],
            'original_gpu_stage_seconds': job['gpu_stage_seconds'],
            'scheduler_failure_preserved': True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--spec', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--retry-evidence', type=Path)
    p.add_argument('--watchdog-evidence', type=Path)
    p.add_argument('--resource-exception', type=Path)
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
        resource_admission = None
        if a.resource_exception:
            assert not a.retry_evidence and not a.watchdog_evidence and len(a.spec) == 1
            assert (manifest['dataset_id'], n, method, job['seconds']) == (
                'minilm-mix', 2_000_000, 'U2-n60', 10800
            )
            resource_admission = check_minilm_resource_exception(a.root, a.resource_exception, jp, sp, job, spec, fit, manifest)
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
        elif job['seconds'] > (4800 if n == 2000000 else 2400) and not a.resource_exception:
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
                       'method': method, 'training_size': n, 'search_execution': execution,
                       'resource_exception': resource_admission})
    write(a.output, {'schema': 'benchmark-manager-public-projection-admission-v1', 'status': 'admitted',
                     'retry_evidence': binding(a.retry_evidence) if a.retry_evidence else None,
                     'watchdog_evidence': binding(a.watchdog_evidence) if a.watchdog_evidence else None,
                     'resource_exception': binding(RESOURCE_EXCEPTION_PATH) if a.resource_exception else None,
                     'failures': [], 'cells': result, 'reviewer': binding(__file__),
                     'freeze': binding(freeze_path), 'test_values_read': False,
                     'scope': 'Public insertion only; exact saved train map, all ordered role/search inputs and frozen insertion settings.'})
    print(binding(a.output))


if __name__ == '__main__':
    main()
