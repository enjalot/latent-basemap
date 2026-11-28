"""Close both exact dataset records from the executed shared cohort review."""
from .manager_checkpoint_0808_v1 import ROOT, REPO, bind, bound, execute, read, sha, save


def main():
    path = ROOT/'reports/test-reports/fineweb-wiki-2m-source-register-cohort-manager-review-v1.json'
    assert sha(path) == '2f26b7b2924d0d4da8f224a471821c7d3533d9a2589ee784847ed39f4ce05f70'
    review = read(path)
    assert review['status'] == 'passed' and not review.get('failures')
    assert review['test_coordinates_or_source_vectors_opened'] is False
    assert len(review['reports']) == 2
    assert {r['dataset'] for r in review['reports']} == {'jina-fineweb-en', 'minilm-wikipedia-en'}
    source_audit = bound(review['source_cohort_manager_audit'])
    assert source_audit['status'] == 'passed' and not source_audit.get('failures')
    deps = {}
    for key in ('reviewer', 'numerical_reviewer', 'bootstrap_reviewer'):
        r = review[key]
        assert bind(r['path']) == r
        deps[str(__import__('pathlib').Path(r['path']).relative_to(REPO))] = r['sha256']
    reviewer_exec = execute('manager-fineweb-wiki-2m-source-register-test-cohort-review-v1', deps)
    for item in review['reports']:
        ds = item['dataset']
        folder = ROOT/f'reports/test-reports/{ds}-2m-pooled-v1'
        ad_path = folder/'cohort-manager-admission-v2.json'
        ad = read(ad_path)
        assert ad['status'] == 'admitted' and not ad['failures']
        assert ad['dataset_id'] == ds and ad['training_rows'] == 2000000
        assert item['status'] == 'passed' and item['dimension'] == 'source_register'
        assert (item['method_panels'], item['absolute_cohort_intervals_checked'], item['paired_cohort_intervals_checked'], item['paired_pooled_intervals_checked']) == (9,54,18,18)
        completion = bound(item['completion'])
        assert completion['status'] == 'complete' and completion['schema'] == 'benchmark-test-cohort-report-completion-v1'
        assert completion['dataset_id'] == ds and completion['training_rows'] == 2000000
        assert completion['spec'] == ad['report_spec'] and completion['base_test_report'] == ad['base_completion']
        spec = bound(completion['spec'])
        assert completion['cohort_axis'] == spec['cohort_axis']
        assert completion['query_count'] == 4096 and completion['base_comparison_count'] == 18
        assert len(completion['reports']) == 9
        for r in completion['reports'].values():
            bound(r)
        bound(completion['paired_cohort_comparisons'])
        producer_exec = execute(f'{ds}-2m-test-cohort-source-register-v2', ad['producer_dependencies'], ad['scheduler_spec'])
        assert item['completion']['path'] in read(producer_exec['receipt']['path'])['expected_outputs']
        pooled = bound(ad['base_execution_closure'])
        assert pooled['status'] == 'passed' and not pooled['failures']
        assert pooled['dataset'] == ds and pooled['training_rows'] == 2000000 and len(pooled['reports']) == 1
        executions = []
        for old in pooled['executions']:
            job = bound(old['receipt'])
            executions.append(execute(job['id'], old['unchanged_dependencies'], old['spec']))
        executions += [producer_exec, reviewer_exec]
        save(folder/'all3-report-manager-execution-closure-v1.json', {
            'schema': 'manager-test-report-execution-closure-v4', 'dataset': ds, 'training_rows': 2000000,
            'reports': pooled['reports'] + [{'completion': item['completion'], 'numerical_review': bind(path),
                                          'checked_counts': {k: v for k, v in item.items() if k not in ('completion','dataset','status')}}],
            'executions': executions, 'accepted_metadata': [bind(ad_path), ad['base_execution_closure'], review['source_cohort_manager_audit']],
            'shared_numerical_review': bind(path), 'selected_parent_record': item,
            'scope': 'Three methods; pooled and registered one-source cohort intervals. Each exact dataset record is selected from the shared executed review. No between-cohort disparity claim.'})


if __name__ == '__main__':
    main()
