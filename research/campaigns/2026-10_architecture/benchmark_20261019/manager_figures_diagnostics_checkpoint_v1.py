"""Close the 4M diagnostic execution and admit copied report figures."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from .manager_checkpoint_0808_v1 import ROOT, REPO, bind, bound, execute, read, sha, save


def streamed_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    admission = ROOT/'reports/openalex4m-N2-diagnostics-manager-admission-v2.json'
    assert sha(admission) == 'af6871d07d451a4220d2ece54992f2e3e844766ae8cc7af3cfcb165fa4d972e6'
    ad = read(admission)
    rp = ROOT/'reports/openalex4m-registered-diagnostics-independent-review-v2.json'
    assert sha(rp) == 'ce871c8cca5d300eb9dc0a6c3e05729e0aa46ee60c18455fa15858ebac5bb8b1'
    review = read(rp)
    assert review['status'] == 'passed' and not review['failures'] and review['test_queries_opened'] is False
    assert len(review['reviews']) == 1
    nr = review['reviews'][0]
    assert (nr['dataset_id'], nr['method'], nr['training_rows']) == ('openalex-denseon', 'N2', 4000000)
    assert nr['geometry_queries_replayed'] == 4096 and nr['geometry_K_values'] == [5,15,50,100,250,500,1000]
    assert nr['source_query_vectors_bit_exact'] is True
    assert [v['rows'] for v in nr['collapse_panels']] == [4000000,1000000,12000000]
    assert streamed_sha(nr['input']['path']) == nr['input']['sha256']
    executions = [execute('openalex-denseon-rowwise4m-N2-registered-diagnostics-v2', ad['producer_dependencies'], ad['producer_job']),
                  execute('openalex-denseon-rowwise4m-N2-registered-diagnostics-independent-review-v2', ad['reviewer_dependencies'], ad['reviewer_job'])]
    save(ROOT/'reports/openalex4m-N2-diagnostics-manager-execution-closure-v2.json', {
        'schema': 'manager-diagnostics-execution-closure-v1', 'producer_admission': bind(admission),
        'cells': [{'dataset_id': nr['dataset_id'], 'method': 'N2', 'training_rows': 4000000,
                   'diagnostic_output': nr['input'], 'independent_review': bind(rp)}],
        'executions': executions, 'test_queries_opened': False,
        'scope': 'Independent geometry and collapse reconstruction passed; output bytes verified by streaming without loading the 832 MiB JSON into this metadata reviewer.'})

    folder = ROOT/'reports/accepted-results/plots/accepted-v8-B250-20261020T111739Z'
    p = read(folder/'provenance.json')
    adp = ROOT/'reports/accepted-results/candidate-v8-current-20261020T111739Z-manager-publication-admission-v1.json'
    ead = read(adp)
    assert p['input_export'] == ead['export'] and p['root_admission'] == bind(adp)
    assert p['aliases']['score_row_count'] == 63 and p['interval_count'] == 18
    prior = read(ROOT/'reports/accepted-results/plots-v8-102437-manager-admission-v1.json')
    executions = [execute('accepted-results-plot-v8-B250-20261020T111739Z', prior['executions'][0]['dependencies']),
                  execute('accepted-results-plot-v4-tests-v1', prior['executions'][1]['dependencies'])]
    assert bind(prior['qualification']['junit']['path']) == prior['qualification']['junit']
    assert all(bind(v['path']) == v for v in p['outputs'].values())
    save(ROOT/'reports/accepted-results/plots-v8-111739-manager-admission-v1.json', {
        'schema': 'manager-accepted-plots-review-v1', 'export_admission': bind(adp),
        'outputs': p['outputs'], 'provenance': bind(folder/'provenance.json'),
        'executions': executions, 'qualification': prior['qualification'],
        'visual_review': 'Qualified unchanged plotter and registered ordering/scale. Current development PNG inspected by ROOT; missing cells remain visible. No outcome recomputation.'})

    folder = ROOT/'reports/density-curve/openalex-n2-density-growth-v1-20261020T1125Z'
    p = read(folder/'provenance.json')
    expected = {'density_report_binding': 'b0c82c7a0ecd9f43d167f0ae198daa1577bec6a846b8ce116b26ab4ca1b0be42',
                'density_closure_binding': '208b6559b119ff7b2b1a5327a8abd8530e0dcb8618baae47fc312981d2610344',
                'growth_report_binding': '6a2ea9b0261d0481019772d003633f3b34eb8667b1f36fc05055d8766b069873'}
    inputs = {k: bound(v) for k, v in p['inputs'].items()}
    for k, v in expected.items():
        assert p['inputs'][k]['sha256'] == v
    density, growth = inputs['density_report_binding'], inputs['growth_report_binding']
    assert inputs['growth_review_binding']['status'] == 'passed'
    for source, plotted in zip(density['panels'], p['density_reference_prefixes'], strict=True):
        assert source['prefix_rows'] == plotted['prefix_rows']
        assert source['truth_identity_sha256'] == plotted['truth_identity_sha256']
        for budget, target in plotted['budgets'].items():
            raw = source['budgets'][budget]
            assert target == {'actual_budget': raw['mean_actual_budget'], 'mean_recall': raw['mean_recall'], 'pointwise_ci95': raw['ci95_percentile']}
    for k, v in p['growth_panels'].items():
        assert v == {name: growth['panels'][k][name] for name in ('distance_spearman', 'aligned_movement_normalized')}
    plotter = 'experiments/benchmark_20261019/plot_openalex_density_growth_v1.py'
    test = 'experiments/benchmark_20261019/tests/test_plot_openalex_density_growth_v1.py'
    assert sha(REPO/plotter) == '598a9d009cdf366b0f7f6477d50ac39ecece52cd6690dde7531a6b4f46a41f5e'
    assert sha(REPO/test) == '2e5b703db19502184c644ffad89c2140e43161b1da2aa0a19f710c308d9e109a'
    executions = [execute('openalex-density-growth-plot-v1-20261020T1125Z', {plotter: sha(REPO/plotter)}),
                  execute('openalex-density-growth-plot-tests-v2', {plotter: sha(REPO/plotter), test: sha(REPO/test)})]
    junit = ROOT/'reports/openalex-density-growth-plot-tests-v2.xml'
    suites = list(ET.parse(junit).getroot().iter('testsuite'))
    assert sum(int(s.attrib['tests']) for s in suites) == 3
    assert all(int(s.attrib.get(k, 0)) == 0 for s in suites for k in ('failures','errors','skipped'))
    assert all(bind(v['path']) == v for v in p['artifacts'].values())
    save(folder/'manager-publication-admission-v1.json', {
        'schema': 'manager-accepted-density-growth-figure-admission-v1', 'provenance': bind(folder/'provenance.json'),
        'inputs': p['inputs'], 'outputs': p['artifacts'], 'executions': executions,
        'qualification': {'junit': bind(junit), 'passed': 3},
        'visual_review': 'ROOT inspected the complete PNG. Density panels label separate projected-only reference sizes and actual budgets. Growth panels retain the 15k/30k training-dose caveat; no growth uncertainty claimed.',
        'estimates_recomputed': False})


if __name__ == '__main__':
    main()
