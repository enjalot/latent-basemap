"""Bind a pilot held-out report to accepted score panels and frozen consumers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .publish_first_test_gate import binding, read, write
from .test_report_v2 import _load_score, _expected_reference_roles


def _expected_panels(training_rows):
    if int(training_rows) == 524288:
        return {'ref-train-512k', 'ref_heldout_1000000', 'train_union_proj_3x'}
    if int(training_rows) == 2000000:
        return {'ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m'}
    raise ValueError('unregistered test report training size')


def _validate_score_grid(training_rows, entries, methods):
    panels = _expected_panels(training_rows)
    expected = {(m, p) for m in methods for p in panels}
    seen = {(entry.get('method'), entry.get('reference_panel')) for entry in entries}
    if len(entries) != len(expected) or seen != expected:
        raise ValueError('test report must bind exactly the registered method/panel grid')
    for entry in entries:
        expected_roles = _expected_reference_roles(entry['reference_panel'])
        if expected_roles is None:
            raise ValueError('unregistered reference panel')
    return expected


def review(request_path: Path, output: Path):
    assert not output.exists()
    request = read(request_path)

    def verify(item):
        actual = binding(item['path'])
        assert actual == item, item['path']
        return Path(actual['path'])

    spec_path = verify(request['report_spec'])
    job_path = verify(request['scheduler_spec'])
    spec, job = read(spec_path), read(job_path)
    repo = Path(__file__).resolve().parents[2]
    assert job['argv'] == [str(repo/'.venv/bin/python'), '-m',
                          'experiments.benchmark_20261019.test_report_v2', '--spec', str(spec_path)]
    assert not job['gpu'] and not job['is_fit']
    assert 1 <= job['threads'] <= 2 and job['memory_gib'] <= 3
    assert 0 < job['seconds'] <= 1800 and 0 < job['disk_gib'] <= 1
    out = Path(spec['output_dir'])
    assert not out.exists()
    assert job['expected_outputs'] == [str(out/'completion-manifest.json')]
    for path, digest in spec['reporter_code_sha256'].items():
        verify({'path': path, 'sha256': digest})
    assert set(spec['reporter_code_sha256']) == {
        str(repo/'experiments/benchmark_20261019'/name)
        for name in ('test_report_v2.py', 'report.py', 'metrics.py')}
    freeze = read(verify({'path': spec['evaluation_freeze_path'],
                          'sha256': spec['evaluation_freeze_sha256']}))
    assert spec['evaluation_freeze_sha256'] == '794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    registration = read(verify({'path': spec['reporting_registration_path'],
                                'sha256': spec['reporting_registration_sha256']}))
    assert spec['reporting_registration_sha256'] == '59d55f7b5762fb23c07405301a9b117a3feeecada95fb55123185d7de7f3ca7c'
    manifest_path = verify({'path': spec['role_manifest_path'], 'sha256': spec['role_manifest_sha256']})
    manifest = read(manifest_path)
    audit = read(verify({'path': spec['role_audit_path'], 'sha256': spec['role_audit_sha256']}))
    assert audit['status'] == 'passed' and not audit['failures']
    assert audit['manifest_sha256'] == spec['role_manifest_sha256']
    assert spec['dataset_id'] == manifest['dataset_id'] and spec['role_manifest_id'] == manifest['manifest_id']
    assert spec['training_rows'] in (524288, 2000000)
    ids_path = Path(manifest['role_id_arrays']['test_queries'])
    if not ids_path.is_absolute():
        ids_path = manifest_path.parent/ids_path
    ids_sha = manifest['role_id_sha256']['test_queries']
    verify({'path': str(ids_path), 'sha256': ids_sha})
    groups = audit['query_identity_groups']['test_queries']
    group_path = verify({k: groups[k] for k in ('path', 'sha256')})
    assert np.load(group_path, allow_pickle=False).shape == (4096,)
    accepted = {}
    for item in request['accepted_test_execution_reviews']:
        path = verify(item)
        receipt = read(path)
        assert receipt['status'] == 'passed' and not receipt.get('failures')
        for panel in receipt['panels']:
            key = panel['summary']['path']
            assert key not in accepted
            accepted[key] = (panel, item)
    methods = {'N2', 'U2-d', 'U2-n60'}
    expected = _validate_score_grid(spec['training_rows'], spec['scores'], methods)
    checked = []
    for entry in spec['scores']:
        key = (entry['method'], entry['reference_panel'])
        assert key in expected
        expected.remove(key)
        assert {'dataset': spec['dataset_id'], 'method': entry['method'],
                'training_size': spec['training_rows']} in freeze['cells']
        path, summary, arrays, _ = _load_score(entry, spec['dataset_id'], spec['training_rows'],
            manifest, manifest_path, spec['role_manifest_sha256'], ids_path, ids_sha)
        accepted_panel, closure = accepted[str(path)]
        assert accepted_panel['summary'] == binding(path)
        current_arrays = {name: binding(path.parent/file) for name, file in summary['arrays'].items()}
        assert current_arrays == accepted_panel['output_arrays']
        assert arrays['budgets'].tolist() == freeze['core_metrics']['budgets']
        assert arrays['recall'].shape == (4096, 6)
        assert arrays['budget_labels'].tolist() == [
            'B15', 'B250', 'B2000', 'fraction_0.01pct', 'fraction_0.1pct', 'fraction_1pct']
        checked.append({'summary': binding(path), 'accepted_execution': closure,
                        'method': entry['method'], 'panel': entry['reference_panel']})
    assert not expected
    contrasts = [r for r in registration['comparisons']
                 if r['candidate'] in methods and r['control'] in methods]
    result = {'schema': 'benchmark-test-report-manager-admission-v2',
              'status': 'admitted', 'failures': [], 'request': binding(request_path),
              'report_spec': binding(spec_path), 'scheduler_spec': binding(job_path),
              'reviewer': binding(__file__), 'panels': checked,
              'absolute_budget_intervals_expected': 54,
              'primary_paired_intervals_expected': len(contrasts)*3*len(registration['primary_budgets']),
              'saved_score_arrays_read': True, 'report_arithmetic_run': False,
              'source_vectors_or_test_coordinates_opened': False}
    write(output, result)
    return {'status': result['status'], 'panels': len(checked), 'output': binding(output)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(review(args.request, args.output)))
