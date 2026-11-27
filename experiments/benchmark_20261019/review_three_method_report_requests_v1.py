"""Admit exact three-method public reports using the qualified frozen consumer."""
import argparse
import json
from pathlib import Path

from . import run_method_comparison_report_v3 as runner
from .manager_checkpoint_0808_v1 import ROOT, REPO, bind, bound, execute, read, sha
from .manager_checkpoint_1115_v1 import save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    old_path = ROOT/'reports/method-comparison/draft-inputs/openalex-2m-three-method-report-manager-admission-v1.json'
    assert sha(old_path) == '56cf9d56704b4327d49f372f90b5a82364bcf3b7367e2188a14250828d0d24f1'
    deps = read(old_path)['unchanged_dependencies']
    for name, digest in deps.items():
        assert sha(REPO/name) == digest
    board = read(ROOT/'reviews.json')
    jobs, preflights = [], []
    for request_path in args.request:
        request = read(request_path)
        bundle_path = Path(request['input_bundle']['path'])
        assert bind(bundle_path) == request['input_bundle']
        bundle, registration, cells = runner.validate_bundle(bundle_path, load_values=False)
        ds, n = bundle['dataset_id'], bundle['training_rows']
        assert ds in ('jina-fineweb-en', 'minilm-wikipedia-en') and n == 2000000
        assert request['dataset_id'] == ds and request['training_rows'] == n
        assert set(bundle['methods']) == set(request['methods']) == {'N2', 'U2-d', 'U2-n60'}
        assert len(cells) == 3
        assert request['bootstrap'] == {'replicates': 2000, 'seed': 20261019,
                                        'resampling_unit': 'audited query identity family'}
        assert bundle['reporting_registration']['sha256'] == '59d55f7b5762fb23c07405301a9b117a3feeecada95fb55123185d7de7f3ca7c'
        for cell in bundle['cells']:
            accepted = next(c for c in board['cells'] if c['dataset'] == ds and c['size'] == n and c['method'] == cell['method'])
            assert accepted['accepted_public_panels'] == 6
            assert cell['execution_review']['path'] == accepted['public_execution_review']
            review = bound(cell['execution_review'])
            assert review['status'] == 'passed' and not review['failures']
            a = {(x['summary']['path'], x['summary']['sha256']) for x in review['panels']}
            b = {(x['summary']['path'], x['summary']['sha256']) for x in cell['panels']}
            assert len(a) == len(b) == 6 and a == b
            assert set(cell['query_roles']) == {'dev_queries', 'fitted_train_prefix4096'}
        jp = Path(request['scheduler_spec']['path'])
        job = bound(request['scheduler_spec'])
        assert job['argv'] == [str(REPO/'.venv/bin/python'), '-m',
            'experiments.benchmark_20261019.run_method_comparison_report_v3',
            '--input-bundle', str(bundle_path), '--output', request['expected_output']]
        assert (job['threads'], job['memory_gib'], job['seconds'], job['gpu'], job['is_fit']) == (2, 1, 900, False, False)
        assert job['disk_gib'] <= 0.05 and job['expected_outputs'] == [request['expected_output']]
        assert not Path(request['expected_output']).exists() and not (ROOT/'jobs'/job['id']).exists()
        mp = ROOT/f'reports/method-comparison/metadata-preflights/{ds}-2m-development-report-v2-preflight.json'
        meta = read(mp)
        assert meta['status'] == 'passed' and meta['input_bundle'] == request['input_bundle']
        execution = execute(f'{ds}-2m-three-method-development-report-v2-metadata-preflight', deps)
        preflights.append({'output': bind(mp), 'execution': execution, 'request': bind(request_path)})
        jobs.append({'dataset_id': ds, 'training_rows': n, 'methods': bundle['methods'],
                     'bundle': request['input_bundle'], 'scheduler_spec': bind(jp),
                     'claim_scope': 'registered_comparison'})
    data = {'schema': 'benchmark-method-report-manager-admission-v1', 'jobs': jobs,
            'qualified_source_sha256': deps, 'metadata_preflights': preflights,
            'prior_qualified_admission': bind(old_path), 'score_values_read': False,
            'resource_policy': 'Each report is 2 CPU / 1 GiB within the metrics 10 CPU / 20 GiB pool.',
            'final_independent_output_review_required': True}
    save(args.output, data)
    # This is an execution admission, distinct from final numerical acceptance.
    data = read(args.output)
    data['status'] = 'admitted'
    args.output.write_text(json.dumps(data, indent=2, sort_keys=True)+'\n')


if __name__ == '__main__':
    main()
