"""Close the executed ILP64 runtime against prior admission and fit review."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .publish_first_test_gate import binding, read, sha, write


def review(request_path, output):
    assert not output.exists()
    request = read(request_path)
    for item in request.values():
        assert binding(item['path']) == item
    admission = read(request['admission']['path'])
    accepted = read(request['fit_review']['path'])
    runtime = read(request['runtime_receipt']['path'])
    contract = read(request['runtime_contract']['path'])
    job = read(request['job_receipt']['path'])
    spec = read(request['job_spec']['path'])
    assert admission['status'] == 'admitted' and not admission['failures']
    assert accepted['status'] == 'passed' and not accepted['failures']
    cells = [c for c in admission['cells'] if c['scheduler_spec'] == request['job_spec']]
    assert len(cells) == 1
    cell = cells[0]
    qualification = cell['runtime_qualification']
    assert qualification['contract'] == request['runtime_contract']
    assert qualification['wrapper'] == binding(contract['wrapper_path'])
    assert job['status'] == runtime['status'] == 'complete'
    assert job['returncode'] == runtime['fit_exit_code'] == 0
    assert job['id'] == spec['id']
    canonical_job = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    assert canonical_job == job['spec_sha256']
    retained_spec = Path(request['job_receipt']['path']).parent / 'spec.json'
    assert read(retained_spec) == spec
    expected_schema = {'umap-scipy-ilp64-runtime-contract-v2': 'umap-scipy-ilp64-runtime-execution-v2',
                       'umap-scipy-ilp64-runtime-contract-v3': 'umap-scipy-ilp64-runtime-execution-v3'}
    assert runtime['schema'] == expected_schema[contract['schema']]
    assert runtime['contract_path'] == request['runtime_contract']['path']
    assert runtime['contract_sha256'] == request['runtime_contract']['sha256']
    assert runtime['wrapper_path'] == contract['wrapper_path']
    assert runtime['wrapper_sha256'] == contract['wrapper_sha256']
    assert binding(runtime['fit_spec_path']) == cell['fit_spec']
    assert runtime['fit_spec_sha256'] == cell['fit_spec']['sha256']
    fit_binding = binding(runtime['fit_receipt_path'])
    assert runtime['fit_receipt_sha256'] == fit_binding['sha256']
    assert accepted['fit_receipt'] == fit_binding
    assert accepted['scheduler_receipt'] == request['job_receipt']
    assert accepted['role_audit'] == cell['role_audit']
    assert accepted['fit_spec'] == cell['fit_spec']
    assert accepted['dataset'] == cell['dataset']
    assert accepted['method'] == cell['method']
    assert accepted['training_size'] == cell['training_rows']
    assert runtime['imported_runtime'] == qualification['actual_runtime_preflight']
    assert runtime['effective_recipe'] == contract['effective_recipe'] == cell['parameters']
    if contract['schema'].endswith('-v2'):
        assert runtime['spectral_call_binding'] == contract['expected_eigsh_call']
    else:
        assert 'spectral_call_binding' not in runtime and 'expected_eigsh_call' not in contract
    assert spec['argv'] == [contract['base_python'], contract['wrapper_path'], '--contract',
                            request['runtime_contract']['path'], runtime['fit_spec_path']]
    assert spec['expected_outputs'] == [runtime['fit_receipt_path'], request['runtime_receipt']['path']]
    assert all(Path(p).is_file() for p in spec['expected_outputs'])
    assert not spec['gpu'] and spec['threads'] == 4
    assert spec['memory_gib'] == cell['host_memory_gib']
    assert job['wall_seconds'] <= spec['seconds'] == cell['watchdog_seconds']
    assert job['peak_sampled_rss_bytes'] <= spec['memory_gib'] * 1024**3
    threads = runtime['effective_thread_environment']
    assert threads['NUMBA_NUM_THREADS'] == '4'
    assert all(v == '1' for k, v in threads.items() if k != 'NUMBA_NUM_THREADS')
    assert all(v == '4' for v in runtime['inherited_thread_environment'].values())
    repo = Path(contract['repository_root'])
    dependencies = dict(contract['code_dependencies'])
    dependencies[contract['umap_run_path']] = contract['umap_run_sha256']
    dependencies[contract['wrapper_path']] = contract['wrapper_sha256']
    snapshots = []
    for key in ('source_snapshot_before', 'source_snapshot_after'):
        snapshot = read(job[key]['path'])
        digest = hashlib.sha256(json.dumps(snapshot['files'], sort_keys=True).encode()).hexdigest()
        assert digest == snapshot['identity_sha256'] == job[key]['identity_sha256']
        for name, expected in dependencies.items():
            assert sha(name) == expected
            assert snapshot['files'][str(Path(name).relative_to(repo))] == expected
            assert sha(Path(snapshot['object_directory']) / expected) == expected
        snapshots.append(binding(job[key]['path']))
    build_path = Path(contract['build_receipt_path'])
    assert sha(build_path) == contract['build_receipt_sha256'] == runtime['build_receipt_sha256']
    assert runtime['build_receipt_path'] == str(build_path)
    build = read(build_path)
    build_review = read(qualification['build_review']['path'])
    assert binding(qualification['build_review']['path']) == qualification['build_review']
    assert build_review['status'] == 'passed' and not build_review['failures']
    assert build_review['build_receipt'] == binding(build_path)
    checked_runtime_files = 0
    for rel, expected in build['overlay_files'].items():
        assert sha(Path(build['overlay_path']) / rel) == expected
        checked_runtime_files += 1
    for name, expected in build['original_runtime']['module_file_hashes_after'].items():
        assert sha(name) == expected
        checked_runtime_files += 1
    for name, expected in build['mkl_libraries'].items():
        assert sha(Path(contract['mkl_library_directory']) / name) == expected
        checked_runtime_files += 1
    assert sha(Path(contract['base_python']).resolve()) == contract['base_python_binary_sha256']
    result = {'schema': 'benchmark-manager-umap-ilp64-execution-review-v1',
              'status': 'passed', 'failures': [], 'reviewed_utc': datetime.now(timezone.utc).isoformat(),
              'request': binding(request_path), 'reviewer': binding(__file__),
              'dataset': cell['dataset'], 'method': cell['method'], 'training_rows': cell['training_rows'],
              'fit_review': request['fit_review'], 'runtime_receipt': request['runtime_receipt'],
              'runtime_admission': request['admission'], 'executed_dependencies': dependencies,
              'snapshots': snapshots, 'runtime_files_rehashed': checked_runtime_files,
              'effective_thread_environment': threads,
              'other_source_changes': job['source_files_changed_during_job'],
              'scope': 'Completed frozen UMAP fit and exact admitted isolated runtime. The prior spectral intercept is a bound diagnostic, not a trace of this completed run; success does not prove the native cause of earlier crashes.',
              'source_vectors_or_test_values_read': False}
    write(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.request, args.output)
    print(json.dumps({'status': result['status'], 'runtime_files_rehashed': result['runtime_files_rehashed']}))
