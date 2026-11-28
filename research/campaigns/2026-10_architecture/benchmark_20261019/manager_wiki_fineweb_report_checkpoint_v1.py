"""Close reviewed 2M reports and admit their frozen one-source cohort reports."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .manager_checkpoint_0808_v1 import ROOT, REPO, bind, bound, execute, read, sha
from .test_cohort_report_v2 import validate_metadata_binding


def save(path, data):
    data.update(failures=[], reviewed_utc=datetime.now(timezone.utc).isoformat(),
                reviewer=bind(__file__), source_vectors_or_test_coordinates_opened=False)
    with path.open('x') as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write('\n')
    print(json.dumps(bind(path)))


def main():
    base = 'experiments/benchmark_20261019/'
    dev_ad_path = ROOT/'reports/method-comparison/draft-inputs/wiki-fineweb-2m-development-report-manager-admission-v2.json'
    assert sha(dev_ad_path) == '6627f12716692347b7c715f1666ac135c1dd3d590c64ae81b40b267dd6749e4c'
    dev_ad = read(dev_ad_path)
    index_path = ROOT/'reports/test-reports/fineweb-wiki-2m-source-register-cohort-requests-v2.json'
    assert sha(index_path) == 'ad96c0e58e51115394a39fbb0942063d960a6bed17c8b6fc14aa083386030780'
    index = read(index_path)
    assert {v['dataset_id'] for v in index['cohorts']} == {'jina-fineweb-en', 'minilm-wikipedia-en'}
    freezes = read(ROOT/'registrations/evaluation-freeze-v1.json')
    assert sha(ROOT/'registrations/evaluation-freeze-v1.json') == '794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    helper = base+'review_development_reports.py'
    assert sha(REPO/helper) == 'a78726c87992316704d1522eec04e356fec70c8e993d47f2b7f3cc76ad8cfd1e'
    for item in index['cohorts']:
        ds = item['dataset_id']
        folder = ROOT/f'reports/test-reports/{ds}-2m-pooled-v1'
        dev_path = ROOT/f'reports/method-comparison/draft-inputs/{ds}-2m-three-method-development-report-v2-independent-review-v1.json'
        dev = read(dev_path)
        assert dev['status'] == 'passed' and not dev.get('failures')
        assert dev['dataset_id'] == ds and dev['training_rows'] == 2000000
        assert dev['methods'] == ['N2', 'U2-d', 'U2-n60'] and dev['fitted_dev_gaps_checked'] == 9
        assert dev['paired_budget_effects_checked'] == 36 and dev['test_queries_or_vectors_opened'] is False
        assert dev['manager_admission'] == bind(dev_ad_path)
        bound(dev['report'])
        spec_binding = next(x['scheduler_spec'] for x in dev_ad['jobs'] if x['dataset_id'] == ds)
        reviewer = base+'review_method_comparison_report_output_v2.py'
        dev_exec = [execute(f'{ds}-2m-three-method-development-report-v2', dev_ad['qualified_source_sha256'], spec_binding),
                    execute(f'{ds}-2m-three-method-development-report-v2-independent-review-v1',
                            {**dev_ad['qualified_source_sha256'], helper: sha(REPO/helper), reviewer: sha(REPO/reviewer)})]
        save(ROOT/f'reports/method-comparison/draft-inputs/{ds}-2m-three-method-development-manager-execution-closure-v1.json', {
            'status': 'passed', 'schema': 'manager-method-comparison-execution-closure-v1',
            'dataset': ds, 'training_rows': 2000000, 'methods': dev['methods'],
            'independent_review': bind(dev_path), 'report': dev['report'],
            'manager_admission': bind(dev_ad_path), 'executions': dev_exec,
            'paired_budget_effects_checked': 36, 'fitted_dev_gaps_checked': 9,
            'scope': 'Fixed-model pointwise development/fitted reports, with one represented source cohort.'})
        request = bound(item['request'])
        spec = bound(item['report_spec'])
        job = bound(item['scheduler_spec'])
        binding = bound(item['binding'])
        completion = bound(item['base_completion'])
        review = bound(item['base_review'])
        admission_path = folder/'manager-admission-v1.json'
        admission = read(admission_path)
        assert admission['status'] == 'admitted' and not admission['failures']
        base_spec = bound(admission['report_spec'])
        assert completion['spec_path'] == admission['report_spec']['path'] and completion['spec_sha256'] == admission['report_spec']['sha256']
        assert completion['status'] == 'complete' and completion['dataset_id'] == ds and completion['training_rows'] == 2000000
        assert completion['query_count'] == 4096 and len(completion['scores']) == 9
        assert review['status'] == 'passed' and not review.get('failures') and len(review['reports']) == 1
        nr = review['reports'][0]
        assert nr['status'] == 'passed' and nr['dataset'] == ds and nr['completion'] == item['base_completion']
        assert nr['absolute_family_intervals'] == 54 and nr['paired_family_intervals'] == 18
        assert nr['families'] == completion['family_count']
        deps = {str(Path(k).relative_to(REPO)): v for k, v in base_spec['reporter_code_sha256'].items()}
        pooled_exec = [execute(f'{ds}-2m-test-report-v1', deps, admission['scheduler_spec']),
                       execute(f'review-{ds}-2m-pooled-test-report-v1', {helper: sha(REPO/helper), base+'review_test_reports_v2.py': '4b7b507c2c58c834cdc5a79e7949f3ca1e604c55c44b3b1938e20a6ebb79b869'})]
        save(folder/'pooled-manager-execution-closure-v1.json', {
            'status': 'passed', 'schema': 'manager-test-report-execution-closure-v1', 'dataset': ds,
            'training_rows': 2000000, 'reports': [{'completion': item['base_completion'], 'numerical_review': item['base_review']}],
            'executions': pooled_exec, 'accepted_metadata': [bind(admission_path)]})
        assert request['report_spec'] == item['report_spec'] and request['scheduler_spec'] == item['scheduler_spec']
        assert spec['dataset_id'] == ds and spec['training_rows'] == 2000000 and spec['cohort_dimension'] == 'source_register'
        assert spec['cohort_axis'] == item['cohort_axis'] and spec['cohort_axis'] in freezes['cohorts']['fields'][ds]
        assert spec['test_report_completion_path'] == item['base_completion']['path'] and spec['test_report_completion_sha256'] == item['base_completion']['sha256']
        for key in ('evaluation_freeze', 'role_manifest', 'role_audit'):
            assert spec[key+'_path'] == base_spec[key+'_path'] and spec[key+'_sha256'] == base_spec[key+'_sha256']
            assert sha(spec[key+'_path']) == spec[key+'_sha256']
        manifest_path = Path(spec['role_manifest_path'])
        manifest, audit = read(manifest_path), read(spec['role_audit_path'])
        assert audit['status'] == 'passed' and not audit['failures']
        assert audit['manifest_sha256'] == spec['role_manifest_sha256'] and audit['manifest_id'] == manifest['manifest_id']
        ids, rows = [Path(manifest[k]['test_queries']) for k in ('role_id_arrays', 'role_arrays')]
        ids = ids if ids.is_absolute() else manifest_path.parent/ids
        rows = rows if rows.is_absolute() else manifest_path.parent/rows
        assert binding['schema'] == 'benchmark-report-cohort-label-binding-v1' and binding['status'] == 'complete'
        assert binding['role'] == 'test_queries' and binding['dimension'] == 'source_register'
        assert binding['dataset_id'] == ds and binding['role_manifest_id'] == manifest['manifest_id']
        validation = validate_metadata_binding(binding, dataset_id=ds, dimension='source_register', manifest=manifest,
            manifest_path=manifest_path, manifest_sha=spec['role_manifest_sha256'], rows_path=rows, ids_path=ids)
        group = audit['query_identity_groups']['test_queries']
        assert group['path'] == spec['identity_group_ids_path'] and group['sha256'] == spec['identity_group_ids_sha256']
        for path, digest in ((ids, manifest['role_id_sha256']['test_queries']), (rows, manifest['role_array_sha256']['test_queries']),
                             (Path(group['path']), group['sha256']), (Path(binding['labels']['path']), binding['labels']['sha256'])):
            assert sha(path) == digest and np.load(path, mmap_mode='r', allow_pickle=False).shape == (4096,)
        cdeps = {str(Path(k).relative_to(REPO)): v for k, v in spec['reporter_code_sha256'].items()}
        assert cdeps == {**deps, base+'test_cohort_report_v2.py': '5dc4915d02207a27e49382fc2acb949ee5f2a04f0f0e23cae38eba88423226f4'}
        assert all(sha(REPO/k) == v for k, v in cdeps.items())
        assert job['argv'] == ['/home/enjalot/code/latent-basemap/.venv/bin/python', '-m', 'experiments.benchmark_20261019.test_cohort_report_v2', '--spec', item['report_spec']['path']]
        assert job['threads'] == 1 and job['memory_gib'] == 2 and job['seconds'] <= 1200 and not job['gpu'] and not job['is_fit']
        assert job['expected_outputs'] == [str(Path(spec['output_dir'])/'completion-manifest.json')]
        assert not Path(spec['output_dir']).exists()
        save(folder/'cohort-manager-admission-v2.json', {
            'status': 'admitted', 'schema': 'manager-test-cohort-admission-v2', 'dataset_id': ds, 'training_rows': 2000000,
            'request': item['request'], 'report_spec': item['report_spec'], 'scheduler_spec': item['scheduler_spec'],
            'base_completion': item['base_completion'], 'base_numerical_review': item['base_review'],
            'base_execution_closure': bind(folder/'pooled-manager-execution-closure-v1.json'),
            'producer_dependencies': cdeps, 'consumer_metadata_validation': validation,
            'scope': 'Run the frozen cohort report and unchanged independent reviewer. One represented source cohort; no between-cohort disparity claim. ROOT execution closure required.'})


if __name__ == '__main__':
    main()
