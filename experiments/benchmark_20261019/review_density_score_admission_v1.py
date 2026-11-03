"""Bind the first fixed-model density score job to its reviewed plan and truth."""
from __future__ import annotations

import argparse
from pathlib import Path

from .publish_first_test_gate import binding, read, sha, write


def review(root: Path, output: Path):
    assert not output.exists()
    here = Path(__file__).resolve().parent
    plan_path = root / 'jobs/specs/openalex2m-N2-density-dev-score-plan-v1.json'
    assert sha(plan_path) == 'a1f72d46efc077f01e7a9a25ff21f2cfc13d0fca2a6edef891d0bc3aa2432962'
    plan = read(plan_path)
    entry = plan['entries'][0]
    assert entry['prefix_count'] == 1000000
    stem = 'openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-v1'
    spec_path = root / f'jobs/specs/{stem}.json'
    job_path = root / f'jobs/specs/{stem}.job.json'
    assert sha(spec_path) == 'a1a334c07c2c2589bcd0f1c3bd1414da5399850cfb6ef87b42346140386b8c82'
    assert sha(job_path) == 'f3366550a588e0ed3b00920b62c529a2bffc874d51d59d532779e09dba3d5e2c'
    spec, job = read(spec_path), read(job_path)
    for rec in spec['bindings'].values():
        assert binding(rec['path']) == rec, rec['path']
    by_path = {v['path']: v for v in spec['bindings'].values()}
    for field, key in [('manifest_path', 'manifest'), ('role_audit_path', 'role_audit'),
                       ('review_bundle_path', 'accepted_score_input_bundle'),
                       ('cohort_receipt_path', 'cohort_receipt'),
                       ('cohort_labels_path', 'cohort_labels')]:
        wanted = {k: entry[key][k] for k in ('path', 'sha256')}
        assert spec[field] == wanted['path'] and by_path[spec[field]] == wanted, field
    for key in ('coordinate_review', 'fit_receipt', 'fit_review', 'projection_ids', 'query_ids'):
        assert by_path[entry[key]['path']] == entry[key], key
    for rec in entry['coordinates'].values():
        assert by_path[rec['path']] == rec
    for key in ('id', 'cohort_axis', 'method_id', 'training_rows', 'query_role', 'prefix_count', 'output_dir'):
        assert spec[key] == entry[key], key
    assert spec['truth_dir'] == entry['truth_directory_expected']
    assert spec['bindings']['truth.json']['path'] == entry['truth_metadata_expected']
    assert spec['expected_outputs'] == job['expected_outputs'] == [entry['expected_summary']]
    assert not Path(spec['output_dir']).exists() and not (root/'jobs'/job['id']).exists()
    for key, value in entry['resources'].items():
        assert job[key] == value, key
    assert job['is_fit'] is False
    assert job['argv'] == [str(here.parents[1]/'.venv/bin/python'), '-m',
                           'experiments.benchmark_20261019.density_curve_score_runner_v3',
                           '--spec', str(spec_path)]
    for key in ('runner', 'scorer'):
        assert binding(plan[key]['path']) == plan[key]
    assert sha(here/'density_native_fit_binding_v3.py') == '4136496c3c1774f04d33663e9652e0a9a233641312c016f24794047c4f995d1b'
    coord_admission_path = root/'reports/manager-openalex2m-N2-density-dev-coordinate-admission-v1.json'
    coord_admission = read(coord_admission_path)
    assert coord_admission['status'] == 'passed' and not coord_admission['failures']
    assert coord_admission['input_bundle'] == entry['accepted_score_input_bundle']
    for name, digest in coord_admission['scorer_sources'].items():
        assert sha(here/name) == digest
    truth_review = read(spec['bindings']['truth_execution_review']['path'])
    assert truth_review['status'] == 'passed' and not truth_review['failures']
    selected = [p for p in truth_review['panels'] if p['panel'] == entry['reference_panel']]
    assert len(selected) == 1
    panel = selected[0]
    assert panel['truth_metadata'] == spec['bindings']['truth.json']
    assert panel['queries'] == 4096 and panel['references'] == 1000000
    assert panel['global_scalar_witnesses_passed'] and panel['ordered_prefix_and_physical_traversal_verified']
    assert truth_review['truth_receipt'] == spec['bindings']['density_curve_truth_receipt.json']
    truth = read(panel['truth_metadata']['path'])
    assert truth['files_sha256'] == panel['files_sha256']
    for name, digest in panel['files_sha256'].items():
        assert by_path[str(Path(spec['truth_dir'])/name)] == {
            'path': str(Path(spec['truth_dir'])/name), 'sha256': digest}
    assert truth['reference_prefix_rows'] == truth['reference_count'] == spec['prefix_count']
    assert truth['fixed_model_training_rows'] == spec['training_rows'] == 2000000
    assert truth['k'] == 15 and truth['metric'] == 'cosine'
    assert truth['reference_role'] == 'proj_4m' and truth['query_role'] == 'dev_queries'
    recipe = spec['registered_recipe']
    assert recipe['arithmetic'] == truth['distance_arithmetic']
    assert recipe['order'] == truth['reference_prefix_selection']['order']
    assert recipe['reference_role'] == truth['reference_role']
    assert recipe['metric'] == truth['metric'] and recipe['prefix_count'] == truth['reference_prefix_rows']
    assert recipe['tie_policy'] == truth['tie_policy']
    write(output, {'schema': 'benchmark-density-score-manager-admission-v1',
                   'status': 'admitted', 'failures': [], 'reviewer': binding(__file__),
                   'plan': binding(plan_path), 'score_spec': binding(spec_path),
                   'scheduler_spec': binding(job_path), 'bindings_checked': len(spec['bindings']),
                   'coordinate_admission': binding(coord_admission_path),
                   'truth_execution_review': spec['bindings']['truth_execution_review'],
                   'qualified_sources': {k: plan[k] for k in ('runner', 'scorer')},
                   'actual_argument_paths_match_frozen_bindings': True,
                   'scope': '1M prefix only; 2M and 4M remain held until independent first-panel review.',
                   'source_vectors_or_test_values_read': False})
    print(binding(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    review(args.root, args.output)
