"""Admit PCA collection reports and close the pooled execution using qualified contracts."""
import json
from pathlib import Path
import numpy as np
from .manager_checkpoint_0808_v1 import ROOT, REPO, bind, bound, execute, read, sha
from .manager_wiki_fineweb_report_checkpoint_v1 import save
from .test_cohort_report_v2 import validate_metadata_binding

def main():
    base='experiments/benchmark_20261019/'
    helper=base+'review_development_reports.py'
    assert sha(REPO/helper)=='a78726c87992316704d1522eec04e356fec70c8e993d47f2b7f3cc76ad8cfd1e'
    ds='monet-dino-pca768';folder=ROOT/f'reports/test-reports/{ds}-2m-pooled-v1'
    freezes=read(ROOT/'registrations/evaluation-freeze-v1.json')
    assert sha(ROOT/'registrations/evaluation-freeze-v1.json')=='794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    rp=folder/'cohorts-v1/source-collection/source-collection-v1.request.json'; req=read(rp)
    assert req['dataset_id']==ds and req['training_rows']==2000000
    assert req['cohort_axis']=='source collection' and req['cohort_dimension']=='source_collection'
    item={'request':bind(rp),'report_spec':req['report_spec'],'scheduler_spec':req['scheduler_spec'],'binding':req['cohort_binding'],'base_completion':req['base_test_report_completion'],'base_review':req['base_test_report_review'],'cohort_axis':'source collection'}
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
                   execute('monet-dino-pca768-2m-test-report-independent-review-v1', {helper: sha(REPO/helper), base+'review_test_reports_v2.py': '4b7b507c2c58c834cdc5a79e7949f3ca1e604c55c44b3b1938e20a6ebb79b869'})]
    save(folder/'pooled-manager-execution-closure-v1.json', {
        'status': 'passed', 'schema': 'manager-test-report-execution-closure-v1', 'dataset': ds,
        'training_rows': 2000000, 'reports': [{'completion': item['base_completion'], 'numerical_review': item['base_review']}],
        'executions': pooled_exec, 'accepted_metadata': [bind(admission_path)]})
    assert request['report_spec'] == item['report_spec'] and request['scheduler_spec'] == item['scheduler_spec']
    assert spec['dataset_id'] == ds and spec['training_rows'] == 2000000 and spec['cohort_dimension'] == 'source_collection'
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
    assert binding['role'] == 'test_queries' and binding['dimension'] == 'source_collection'
    assert binding['dataset_id'] == ds and binding['role_manifest_id'] == manifest['manifest_id']
    validation = validate_metadata_binding(binding, dataset_id=ds, dimension='source_collection', manifest=manifest,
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
        'scope': 'Run the frozen cohort report and unchanged independent reviewer. Collection cohorts use frozen labels and minimum 30-query support; unsupported groups stay missing. ROOT execution closure required.'})

if __name__=='__main__':main()
