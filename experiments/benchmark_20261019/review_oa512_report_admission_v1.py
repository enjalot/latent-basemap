"""Review the narrow legacy OA512 report adapter against qualified report math."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

from . import run_method_comparison_report_legacy_oa512_v2 as runner
from .publish_first_test_gate import binding, read, sha, write
from .review_method_comparison_report_output_v2 import _check_snapshot


def review(root: Path, output: Path):
    assert not output.exists()
    here = Path(__file__).resolve().parent
    parent_path = root/'reports/method-comparison/method-report-v3-manager-admission-v2.json'
    assert sha(parent_path) == '218ce7508c3f8382b605374b440c55767417b05d6166258ea68ee43335a86778'
    parent = read(parent_path)
    assert parent['status'] == 'admitted' and not parent['failures']
    pins = dict(parent['qualified_source_sha256'])
    pins.update({
        'run_method_comparison_report_legacy_oa512_v2.py': 'b21653008833cb78b64fca1cc2b9ce105be2ef9633aa33365f13582eda640e41',
        'tests/test_openalex512_legacy_report_runner_v2.py': '10051960ffee966523e21c95d5642d5c478dbc95382a273753be2c1143f7a0dd',
        'normalize_openalex512_legacy_report_bundle.py': 'e329e727af8ca3e9cb18395086b03be0a29fb0ccfafc5dfa99739c35c4909061',
        'review_method_comparison_report_output_v2.py': '9fb771f7122a655e674415cfe0951fb7fc1c6385b06995242832a19a883d3802',
        'review_method_comparison_report_output_oa512_v1.py': '78e4aa451ded1aa799e5e07716d43b704162deb249a3dbbb860763c0fc09543c',
        'review_development_reports.py': 'a78726c87992316704d1522eec04e356fec70c8e993d47f2b7f3cc76ad8cfd1e',
    })
    for name, digest in pins.items():
        assert sha(here/name) == digest, name
    original = (here/'review_method_comparison_report_output_v2.py').read_text()
    variant = (here/'review_method_comparison_report_output_oa512_v1.py').read_text()
    assert variant == original.replace('run_method_comparison_report_v3 as input_runner',
                                       'run_method_comparison_report_legacy_oa512_v2 as input_runner')
    trees = [ast.parse((here/name).read_text()) for name in
             ('run_method_comparison_report_v3.py', 'run_method_comparison_report_legacy_oa512_v2.py')]
    funcs = [{n.name: ast.dump(n, include_attributes=False) for n in t.body
              if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))} for t in trees]
    changed = {name for name in funcs[0] if funcs[0][name] != funcs[1].get(name)}
    assert changed == {'validate_bundle', 'validate_cell'}
    assert set(funcs[1]) - set(funcs[0]) == {'_fit_artifact_binding'}
    runner.adapter.frozen_function_bindings()
    run_receipts = []
    required = {k:v for k,v in pins.items() if k != 'review_method_comparison_report_output_oa512_v1.py'}
    for job_id in ('openalex512-legacy-report-runner-v2-tests-v2',
                   'openalex512-legacy-report-runner-v2-metadata-preflight-v1'):
        rp = root/'jobs'/job_id/'receipt.json'
        receipt = read(rp)
        spec = read(root/'jobs'/job_id/'spec.json')
        assert receipt['status'] == 'complete' and receipt['returncode'] == 0
        assert receipt['spec_sha256'] == hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        for key in ('source_snapshot_before', 'source_snapshot_after'):
            _check_snapshot(receipt[key], required)
        run_receipts.append(binding(rp))
    log = (root/'jobs/openalex512-legacy-report-runner-v2-tests-v2/stdout.log').read_text()
    assert '4 passed' in log and 'FAILED' not in log
    bundle_path = root/'reports/method-comparison/openalex512k-report-ready-v1/input-bundle.json'
    assert sha(bundle_path) == '664525347069a908ddd50189878d6b3ac431bd21470c10f6f7d13a6af5c3f0db'
    bundle, registration, cells = runner.validate_bundle(bundle_path, load_values=False)
    assert bundle['dataset_id'] == 'openalex-denseon' and bundle['training_rows'] == 524288
    assert set(bundle['methods']) == {'N2', 'U2-d', 'U2-n60'}
    assert len(cells) == 3 and all(len(c['panels']) == 6 for c in cells)
    assert bundle['reporting_registration']['sha256'] == '59d55f7b5762fb23c07405301a9b117a3feeecada95fb55123185d7de7f3ca7c'
    assert bundle['training_rows'] < registration['comparative_claim_min_training_rows']
    preflight = root/'reports/method-comparison/openalex512k-report-ready-v1/runner-v2-metadata-preflight.json'
    assert sha(preflight) == 'cf31140b9f2d441e6d4b213a6d5ebcf804e5d094b1569a7da077b434e2bbfc03'
    assert read(preflight)['status'] == 'passed'
    job_path = root/'jobs/specs/openalex-denseon-524k-method-comparison-report-v2.job.json'
    assert sha(job_path) == '20e143aad20fd3e5d5d1ba1836cbb8f428e58d222e6f838c0b9670ec8a7fe3d7'
    job = read(job_path)
    expected_output = root/'reports/method-comparison/draft-inputs/openalex-denseon-524k-method-comparison-report-v2.json'
    assert job['argv'] == [str(here.parents[1]/'.venv/bin/python'), '-m',
                           'experiments.benchmark_20261019.run_method_comparison_report_legacy_oa512_v2',
                           '--input-bundle', str(bundle_path), '--output', str(expected_output)]
    assert job['expected_outputs'] == [str(expected_output)] and not expected_output.exists()
    assert not (root/'jobs'/job['id']).exists()
    assert (job['threads'],job['memory_gib'],job['seconds'],job['disk_gib']) == (2,1,600,.02)
    assert job['gpu'] is False and job['is_fit'] is False
    write(output, {'schema':'benchmark-method-report-manager-admission-v1', 'status':'admitted',
                   'failures':[], 'reviewer':binding(__file__), 'parent_admission':binding(parent_path),
                   'qualification_receipts':run_receipts, 'metadata_preflight':binding(preflight),
                   'qualified_source_sha256':pins, 'independent_reviewer_only_imports_changed':True,
                   'report_arithmetic_ast_unchanged':True, 'score_values_read':False,
                   'jobs':[{'dataset_id':'openalex-denseon','training_rows':524288,
                            'methods':bundle['methods'],'bundle':binding(bundle_path),
                            'scheduler_spec':binding(job_path),'claim_scope':'pilot_only'}],
                   'resource_policy':'data_roles 2 CPU / 1 GiB pool; independent output review required.'})
    print(binding(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    review(args.root, args.output)
