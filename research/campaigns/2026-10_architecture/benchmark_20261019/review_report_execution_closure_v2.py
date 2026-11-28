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


def review(root, request_path, output):
    assert not output.exists()
    request = read(request_path)
    repo = Path(__file__).resolve().parents[2]
    completed, executions = set(), []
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
        for key in ('source_snapshot_before', 'source_snapshot_after'):
            snapshot = read(job[key]['path'])
            digest = hashlib.sha256(json.dumps(snapshot['files'], sort_keys=True).encode()).hexdigest()
            assert digest == snapshot['identity_sha256'] == job[key]['identity_sha256']
            for relative, expected in deps.items():
                assert snapshot['files'][relative] == expected
                assert sha(repo / relative) == expected
                assert sha(root / 'code/objects' / expected) == expected
        completed.update(job['expected_outputs'])
        executions.append({'receipt': item['receipt'], 'spec': binding(spec_path),
                           'unchanged_dependencies': deps,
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
    result = {'schema': 'manager-test-report-execution-closure-v3', 'status': 'passed',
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
