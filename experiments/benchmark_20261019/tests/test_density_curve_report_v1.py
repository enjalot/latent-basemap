import numpy as np

from experiments.benchmark_20261019 import density_curve_report_v1 as report
from experiments.benchmark_20261019.review_development_reports import bootstrap as independent_bootstrap


def test_absolute_interval_matches_registered_group_bootstrap():
    values=np.array([0.1,0.2,0.8,0.9],dtype=np.float64)
    groups=np.array([10,10,20,30],dtype=np.uint64)
    got=report._absolute(values,groups)
    expected=report.paired_query_bootstrap(values,np.zeros_like(values),n_boot=2000,
                                           seed=20261019,groups=groups)
    assert got['mean_recall']==np.mean(values)
    assert got['ci95_percentile']==expected['ci95_percentile']
    assert got['resampling_unit']=='family'
    assert got['resampling_unit_count']==3
    np.testing.assert_allclose(got['ci95_percentile'],independent_bootstrap(values,groups),rtol=0,atol=0)


def test_singleton_identity_components_use_query_resampling():
    values=np.array([0.0,0.25,1.0],dtype=np.float64)
    groups=np.array([4,5,6],dtype=np.uint64)
    got=report._absolute(values,groups)
    assert got['resampling_unit']=='query'
    assert got['resampling_unit_count']==3


def test_report_is_descriptive_across_distinct_truth_panels(monkeypatch):
    groups=np.arange(4096,dtype=np.uint64)
    fields=np.array(['Biology']*40+['__unknown__']*(4096-40),dtype='<U32')
    shared={'registration':{},'manifest':{'manifest_id':'m'},'manifest_path':'/tmp/manifest.json','manifest_sha256':'f',
            'audit':{},'ids_path':'/tmp/ids.npy','ids_file_sha':'a','ids_content_sha_int64':'b',
            'rows_path':'/tmp/rows.npy','rows_file_sha':'c','groups_path':'/tmp/groups.npy',
            'groups_sha':'d','groups':groups,'field_path':'/tmp/fields.npy','field_sha':'e',
            'fields':fields,'cohort_binding':{}}
    monkeypatch.setattr(report,'_shared',lambda spec:shared)
    def panel(spec_panel,prefix,_shared,metadata_only=False):
        recall=np.full((4096,6),prefix/4_000_000,dtype=np.float64)
        return (f'/tmp/summary-{prefix}.json',{'comparison_identity':{'truth_identity_sha256':f'truth-{prefix}'}},
                {'recall':recall,'conditional_recall':recall.copy(),'coverage':np.ones(4096),
                 'requested_budget_over_full_reference_count':np.full((4096,6),0.01),
                 'actual_budget_over_eligible_reference_count':np.full((4096,6),0.01),
                 'actual_budget':np.ones((4096,6))})
    monkeypatch.setattr(report,'_panel',panel)
    spec={'registration':{},'role_manifest':{},'role_audit':{},'field_cohort_receipt':{},
          'panels':[{'prefix_rows':n,'summary':{'path':f'/tmp/s{n}','sha256':'x'},
                     'accepted_output_review':{},'role_audit_sha256':'a'}
                    for n in (1_000_000,2_000_000,4_000_000)]}
    out=report.build_report(spec)
    assert [p['prefix_rows'] for p in out['panels']]==[1_000_000,2_000_000,4_000_000]
    assert all(len(p['budgets'])==6 for p in out['panels'])
    assert all(p['truth_identity_sha256']=='truth-'+str(p['prefix_rows']) for p in out['panels'])
    assert 'paired_comparisons' not in out
    for p in out['panels']:
        cohorts={x['field']:x for x in p['field_cohorts']}
        assert cohorts['Biology']['status']=='scored'
        assert len(cohorts['Biology']['budgets'])==6
        assert cohorts['__unknown__']['status']=='unsupported_unknown'


def test_preflight_requires_three_distinct_prefixes():
    spec={'panels':[{'prefix_rows':1_000_000},{'prefix_rows':2_000_000}]}
    try:
        report.preflight_spec(spec)
    except (KeyError,ValueError):
        pass
    else:
        raise AssertionError('incomplete panel set must reject')
