"""Close the three admitted 2M geometry/collapse executions and reviews."""
from .manager_checkpoint_0808_v1 import ROOT, bind, bound, execute, read, sha
from .manager_checkpoint_1115_v1 import save


def main():
    ap = ROOT/'reports/2m-diagnostics-additional-manager-admission-20261020T1112Z-v1.json'
    assert sha(ap) == 'f4d82fd8c27e7084c1682e94f375dc96d16bf794c6351a5a3d2a702714eb6354'
    admission = read(ap)
    assert admission['status'] == 'passed' and not admission['failures']
    old = read(ROOT/'reports/diagnostics-refresh-v1/manager-execution-closure-v1.json')
    reviewer_deps = old['executions'][0]['unchanged_dependencies']
    producer_deps = old['executions'][1]['unchanged_dependencies']
    cells, executions = [], []
    for item in admission['jobs']:
        ds, method = item['dataset'], item['method']
        path = ROOT/f'reports/{ds}-2m-{method}-diagnostics-manager-review-v1.json'
        report = read(path)
        assert report['status'] == 'passed' and not report['failures']
        assert report['test_queries_opened'] is False and len(report['reviews']) == 1
        nr = report['reviews'][0]
        assert (nr['dataset_id'], nr['method'], nr['training_rows']) == (ds, method, 2000000)
        assert nr['geometry_queries_replayed'] == 4096
        assert nr['geometry_K_values'] == [5, 15, 50, 100, 250, 500, 1000]
        assert nr['source_query_vectors_bit_exact'] is True
        assert [x['rows'] for x in nr['collapse_panels']] == [2000000, 1000000, 6000000]
        bound(nr['input'])
        producer = bound(nr['execution_review']['job'])
        executions.append(execute(producer['id'], producer_deps, item['job']))
        executions.append(execute(f'manager-{ds}-2m-{method}-diagnostics-review-v1', reviewer_deps))
        cells.append({'dataset_id': ds, 'method': method, 'training_rows': 2000000,
                      'diagnostic_output': nr['input'], 'independent_review': bind(path),
                      'producer_execution_receipt': nr['execution_review']['job']})
    save(ROOT/'reports/2m-diagnostics-additional-manager-execution-closure-1117-v1.json', {
        'schema': 'manager-diagnostics-execution-closure-v1', 'producer_admission': bind(ap),
        'cells': cells, 'executions': executions, 'test_queries_opened': False})


if __name__ == '__main__':
    main()
