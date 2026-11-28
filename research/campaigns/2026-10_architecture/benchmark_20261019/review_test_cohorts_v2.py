"""Use an explicitly bound accepted source-cohort audit with the frozen reviewer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import review_test_cohorts as original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--completion', type=Path, action='append', required=True)
    parser.add_argument('--source-review', type=Path, required=True)
    parser.add_argument('--source-review-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    source = original.load_json(args.source_review, args.source_review_sha256)
    assert source['status'] == 'passed' and not source.get('failures')
    normalized = dict(source)
    if 'receipts' not in source:
        receipt = original.read_binding(source['receipt'])
        manifest = original.read_binding(source['manifest'])
        assert receipt['role_manifest']['sha256'] == source['manifest']['sha256']
        normalized['receipts'] = [{'dataset': manifest['dataset_id'], 'receipt': source['receipt']}]
    result = {
        'schema': 'manager-test-cohort-report-review-v2', 'status': 'passed',
        'reports': [original.audit(path, normalized) for path in args.completion],
        'source_cohort_manager_audit': original.binding(args.source_review),
        'reviewer': original.binding(Path(__file__)),
        'numerical_reviewer': original.binding(Path(original.__file__)),
        'bootstrap_reviewer': original.binding(Path(__file__).with_name('review_development_reports.py')),
        'scope': 'Frozen independent cohort arithmetic with explicit accepted source metadata.',
        'test_coordinates_or_source_vectors_opened': False,
    }
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
