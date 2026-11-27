"""Admit the metadata-only native receipt fix for the first density panel."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from . import density_curve_score_v4 as scorer
from .publish_first_test_gate import binding, read, sha, write
from .review_method_comparison_report_output_v2 import _check_snapshot


PINS = {
    'density_curve_score_v3.py': '9706cbd429ffc366c26ecd0de24746facccd0973a7752079818746f96cd83e6c',
    'density_curve_score_v4.py': '2c52e3f282bab138742841b80bc4e8519653713ab7df57a5afdcd53d290c2ac9',
    'density_curve_score_runner_v4.py': 'fd105536db7144bc8934d99b0399f9dad466c2cbda9fafcdafff82fc4fb33a53',
    'tests/test_density_curve_score_v4_native_receipt.py': 'c1c80c7fe329a8eae6ae1b68fc4e772e85b7c2a90e9b54af59018b47d929ddde',
    'density_native_fit_binding_v3.py': '4136496c3c1774f04d33663e9652e0a9a233641312c016f24794047c4f995d1b',
}


def review(root: Path, output: Path):
    assert not output.exists()
    here = Path(__file__).resolve().parent
    for name, digest in PINS.items():
        assert sha(here/name) == digest, name
    prior_path = root/'reports/openalex2m-density-1m-score-manager-admission-v1.json'
    assert sha(prior_path) == '19b73adf309dee5fd719371df2f9a2027d3c1df53ae3cc4059634c35af61a13c'
    prior = read(prior_path)
    assert prior['status'] == 'admitted' and not prior['failures']
    for key in ('score_spec', 'scheduler_spec', 'plan', 'coordinate_admission', 'truth_execution_review'):
        assert binding(prior[key]['path']) == prior[key]
    old, old_job = read(prior['score_spec']['path']), read(prior['scheduler_spec']['path'])
    stem = 'openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-v2'
    spec_path = root/f'jobs/specs/{stem}.json'
    job_path = root/f'jobs/specs/{stem}.job.json'
    spec, job = read(spec_path), read(job_path)
    assert spec['id'] == job['id'] == stem
    new_out = root/'scores-density-v2/openalex-denseon/N2-2m/dev_queries/field/proj_4m_prefix_1000000'
    additions = {name: binding(here/name) for name in
                 ('density_curve_score_v4.py', 'density_curve_score_runner_v4.py')}
    assert spec == dict(old, id=stem, output_dir=str(new_out),
                        expected_outputs=[str(new_out/'summary.json')],
                        bindings=dict(old['bindings'], **additions))
    argv = list(old_job['argv'])
    argv[2] = 'experiments.benchmark_20261019.density_curve_score_runner_v4'
    argv[4] = str(spec_path)
    assert job == dict(old_job, id=stem, argv=argv, expected_outputs=spec['expected_outputs'])
    assert not new_out.exists() and not (root/'jobs'/job['id']).exists()
    for rec in spec['bindings'].values():
        assert binding(rec['path']) == rec
    test_path = root/'jobs/density-curve-score-v4-native-receipt-tests-v2/receipt.json'
    assert sha(test_path) == '4ec372b637db9a53c7c68e830b4b1ec362301a455145ce6f1d23eb19e52bde21'
    test = read(test_path)
    assert test['status'] == 'complete' and test['returncode'] == 0
    test_spec = read(test_path.parent/'spec.json')
    assert test['spec_sha256'] == hashlib.sha256(json.dumps(test_spec, sort_keys=True).encode()).hexdigest()
    for key in ('source_snapshot_before', 'source_snapshot_after'):
        _check_snapshot(test[key], PINS)
    junit = root/'reports/density-curve-score-v4-native-receipt-tests-v2.junit.xml'
    assert sha(junit) == '8ac4d1ac7be4fa9f182f91857cb0bd024925515f253700b04049576dce58af4a'
    cases = list(ET.parse(junit).getroot().iter('testcase'))
    assert len(cases) == 10 and not any(list(c) for c in cases)
    failed = root/'jobs'/old_job['id']/'receipt.json'
    failure = read(failed)
    assert failure['status'] == 'failed' and failure['returncode'] != 0
    assert not Path(old['expected_outputs'][0]).exists()
    # Exercise the actual metadata path that failed previously, with the
    # accepted real model and coordinates, before starting another score job.
    mp, ap = Path(spec['manifest_path']), Path(spec['role_audit_path'])
    reviewed = scorer._validate_review_bundle(
        Path(spec['review_bundle_path']), manifest_path=mp, manifest=read(mp),
        audit_path=ap, audit=read(ap), training_rows=2000000, method_id='N2',
        query_role='dev_queries', dimension=2)
    fit_path = Path(reviewed['fit_receipt']['path'])
    scorer._validate_coordinate_receipt(fit_path, read(fit_path), method_id='N2',
        training_rows=2000000, dimension=2, review_binding=reviewed)
    write(output, {'schema':'benchmark-density-score-manager-admission-v2',
                   'status':'admitted','failures':[], 'reviewer':binding(__file__),
                   'prior_admission':binding(prior_path), 'preserved_failure':binding(failed),
                   'score_spec':binding(spec_path),'scheduler_spec':binding(job_path),
                   'qualified_source_sha256':PINS,'qualification_job':binding(test_path),
                   'qualification_junit':binding(junit), 'actual_native_metadata_preflight':'passed',
                   'full_score_function_ast_identical_except_receipt_validation':True,
                   'actual_argument_paths_and_scientific_recipe_unchanged':True,
                   'scope':'First1M prefix only; hold2M/4M until independent output review.',
                   'source_vectors_or_test_values_read':False})
    print(binding(output))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    review(args.root, args.output)
