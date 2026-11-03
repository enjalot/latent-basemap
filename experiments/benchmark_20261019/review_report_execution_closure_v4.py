"""Close already reconstructed reports against their exact executed source bytes.

This metadata reviewer does not recalculate statistics or open vector/coordinate
arrays. The request lists numerical reviews and the complete producer/reviewer
execution chain, with dependency digests supplied by the manager.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def binding(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def bound(record):
    assert binding(record['path']) == record, record['path']
    return read(record['path'])


def verify_historical_dependency(*, relative, historical_sha, current_sha, before, after,
                                retained_path, allowlist, evidence, expected_outputs,
                                allowed_evidence, dataset=None, execution_outputs=None):
    """Permit one exact retained historical version and current checkout SHA."""
    assert before == after == historical_sha, f'historical snapshots differ: {relative}'
    assert sha(retained_path) == historical_sha, f'retained source differs: {relative}'
    assert allowlist.get('relative_path') == relative
    assert allowlist.get('historical_sha256') == historical_sha
    assert allowlist.get('current_sha256') == current_sha
    assert allowlist.get('reason'), f'missing compatibility rationale: {relative}'
    assert evidence in allowed_evidence, f'historical allowlist evidence is not declared: {relative}'
    assert evidence in allowlist.get('evidence_reviews', []), relative
    review = bound(evidence)
    assert review.get('status') == 'passed' and not review.get('failures')
    completed = {record.get('completion', {}).get('path') for record in review.get('reports', [])
                 if record.get('status') == 'passed'}
    evidence_mode = allowlist.get('evidence_mode')
    if evidence_mode == 'review_binds_completion_output':
        assert completed.intersection(expected_outputs), f'review does not bind execution output: {relative}'
    elif evidence_mode == 'review_binds_parent_audit_output':
        verify_parent_audit_slice(review, dataset=dataset,
                                  execution_outputs=execution_outputs or {})
    elif evidence_mode == 'review_is_execution_output':
        assert evidence['path'] in expected_outputs, f'review output is not this execution output: {relative}'
        assert completed, f'produced review has no completion bindings: {relative}'
    else:
        raise ValueError(f'unknown historical evidence mode for {relative}')


def verify_parent_audit_slice(review, *, dataset, execution_outputs):
    """Verify a scoped audit is an exact dataset subset of an executed parent."""
    parent_ref = review.get('normalized_parent_review')
    assert isinstance(parent_ref, dict), 'normalized slice lacks parent binding'
    parent_path = parent_ref.get('path')
    parent_sha = parent_ref.get('sha256')
    assert parent_path in execution_outputs, 'parent audit is not an executed output'
    assert sha(parent_path) == parent_sha, 'parent audit SHA mismatch'
    parent = read(parent_path)
    assert parent.get('status') == 'passed' and not parent.get('failures')
    parent_receipt = execution_outputs[parent_path]
    assert parent_receipt.get('status') == 'complete' and parent_receipt.get('returncode') == 0
    assert parent_path in parent_receipt.get('expected_outputs', [])
    expected_records = [record for record in parent.get('reports', [])
                        if record.get('dataset') == dataset and record.get('status') == 'passed']
    selected_records = review.get('reports')
    assert isinstance(selected_records, list) and selected_records == expected_records, \
        'scoped report records are not the exact parent subset for requested dataset'
    expected_completions = [record['completion'] for record in expected_records]
    assert parent_ref.get('selected_completions') == expected_completions, \
        'scoped completion list differs from selected parent records'
    assert parent_ref.get('selected_report_records') == len(expected_records) > 0, \
        'scoped report count differs from parent subset'


def review(root, request_path, output):
    assert not output.exists()
    request = read(request_path)
    repo = Path(__file__).resolve().parents[2]
    completed, executions = set(), []
    execution_outputs = {}
    for item in request['executions']:
        receipt = bound(item['receipt'])
        assert receipt.get('status') == 'complete' and receipt.get('returncode') == 0
        for expected_output in receipt.get('expected_outputs', []):
            execution_outputs[expected_output] = receipt
    for item in request['executions']:
        job = bound(item['receipt'])
        spec_path = Path(item['receipt']['path']).with_name('spec.json')
        spec = read(spec_path)
        assert job['status'] == 'complete' and job['returncode'] == 0
        assert job['id'] == spec['id']
        assert job['spec_sha256'] == hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        assert job['expected_outputs'] == spec['expected_outputs']
        deps = item['dependencies']
        assert deps and not set(deps).intersection(job['source_files_changed_during_job'])
        historical = item.get('historical_dependencies', {})
        assert set(historical).issubset(deps), 'historical allowlist names undeclared dependency'
        for key in ('source_snapshot_before', 'source_snapshot_after'):
            snapshot = read(job[key]['path'])
            digest = hashlib.sha256(json.dumps(snapshot['files'], sort_keys=True).encode()).hexdigest()
            assert digest == snapshot['identity_sha256'] == job[key]['identity_sha256']
            for relative, expected in deps.items():
                assert snapshot['files'][relative] == expected
                assert sha(root / 'code/objects' / expected) == expected
                current_sha = sha(repo / relative)
                if current_sha != expected:
                    if relative not in historical:
                        raise ValueError(f'current source differs without exact historical allowlist: {relative}')
                    allow = historical[relative]
                    verify_historical_dependency(relative=relative, historical_sha=expected,
                        current_sha=current_sha,
                        before=read(job['source_snapshot_before']['path'])['files'][relative],
                        after=read(job['source_snapshot_after']['path'])['files'][relative],
                        retained_path=root / 'code/objects' / expected, allowlist=allow,
                        evidence=allow.get('evidence_review'), expected_outputs=job['expected_outputs'],
                        allowed_evidence=request.get('numerical_reviews', []),
                        dataset=request['dataset'], execution_outputs=execution_outputs)
                elif relative in historical:
                    raise ValueError(f'unnecessary historical allowlist entry for unchanged source: {relative}')
        completed.update(job['expected_outputs'])
        executions.append({'receipt': item['receipt'], 'spec': binding(spec_path),
                           'unchanged_dependencies': deps,
                           'historical_compatibility': historical,
                           'unrelated_changes': job['source_files_changed_during_job']})
    reports = []
    for record in request['numerical_reviews']:
        value = bound(record)
        assert value['status'] == 'passed' and not value.get('failures')
        assert record['path'] in completed
        assert value.get('source_vectors_or_test_coordinates_opened',
                         value.get('test_coordinates_or_source_vectors_opened')) is False
        for item in value['reports']:
            assert item['status'] == 'passed' and item['dataset'] == request['dataset']
            completion = bound(item['completion'])
            assert item['completion']['path'] in completed
            assert completion['status'] == 'complete'
            assert completion['dataset_id'] == request['dataset']
            assert completion['training_rows'] == request['training_rows']
            if 'spec' in completion:
                bound(completion['spec'])
            else:
                assert sha(completion['spec_path']) == completion['spec_sha256']
            if completion['schema'] == 'benchmark-test-report-completion-v1':
                artifacts = completion['scores']
                bound({'path': completion['paired_comparisons_path'],
                       'sha256': completion['paired_comparisons_sha256']})
            elif completion['schema'] == 'benchmark-test-cohort-report-completion-v1':
                artifacts = completion['reports']
                bound(completion['paired_cohort_comparisons'])
            else:
                raise ValueError('Unsupported report completion schema')
            for report in artifacts.values():
                bound(report)
            reports.append({'completion': item['completion'], 'numerical_review': record,
                            'checked_counts': {k: v for k, v in item.items()
                                               if k not in ('completion', 'dataset', 'status')}})
    for record in request.get('accepted_metadata', []):
        value = bound(record)
        assert value['status'] in ('passed', 'admitted') and not value.get('failures')
    result = {'schema': 'manager-test-report-execution-closure-v4-historical-source-compatible', 'status': 'passed',
              'failures': [], 'reviewed_utc': datetime.now(timezone.utc).isoformat(),
              'request': binding(request_path), 'reviewer': binding(__file__),
              'dataset': request['dataset'], 'training_rows': request['training_rows'],
              'reports': reports, 'executions': executions,
              'accepted_metadata': request.get('accepted_metadata', []),
              'source_vectors_or_test_coordinates_read': False}
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
    return {'status': result['status'], 'reports': len(reports), 'output': binding(output)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'request', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(review(args.root, args.request, args.output)))
