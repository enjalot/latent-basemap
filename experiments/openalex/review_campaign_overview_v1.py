"""Independently verify plotted endpoints and cost arithmetic, without new scores."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,time
import numpy as np
C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run():
    started=time.monotonic();folder=C/'campaign-frontier-figures-v3'
    data=read(folder/'plot-data.json');sources={}
    for study,row in data['source_receipts'].items():
        for kind in ['summary','audit']:
            p=Path(row[kind+'_path']);assert sha(p)==row[kind+'_sha256']
        summary=read(Path(row['summary_path']));audit=read(Path(row['audit_path']))
        assert summary['status']=='complete' and audit['status']=='passed'
        assert audit['summary_sha256']==row['summary_sha256'];sources[study]=summary
    for row in data['records']:
        expected=sources[row['study']]['means']
        for key in row['means_key_path']:expected=expected[key]
        np.testing.assert_array_equal(expected,row['means'])
        assert len(expected)==9 and row['dimension'] in [2,3]
    assert len(data['records'])==56 and len(sources)==14
    assert not data['cross_study_significance_claimed'] and not data['selection_changed']
    supplied=data['provider'];p=Path(supplied['source']);assert sha(p)==supplied['source_sha256']
    provider=read(p)
    np.testing.assert_array_equal(supplied['original250k']['recall'],provider['original_250k_prefix']['recall'])
    np.testing.assert_array_equal(supplied['density2m']['recall'],provider['recall'])
    figures={}
    for name in ['campaign-frontier-figures-v3','partial-midpoint-final-figures-v1','nce-continuation-final-figures-v1']:
        f=C/name;r=read(f/'render-receipt.json')
        for filename,digest in r['files'].items():assert sha(f/filename)==digest
        visual=read(f/'visual-review.json');assert visual['status']=='passed'
        figures[name]={'render_sha256':sha(f/'render-receipt.json'),'visual_review_sha256':sha(f/'visual-review.json')}
    costs=read(C/'campaign-cost-summary-v1.json')
    for path,h in costs['sources_sha256'].items():assert sha(Path(path))==h
    for row in costs['study_elapsed']:
        original=read(Path(row['receipt']));assert original['status']=='complete'
        assert original['seconds']==row['seconds']
    throughput=read(C/'placement-throughput-v1/summary.json')
    reconstructed={}
    for threads,estimate in costs['selected_dose_optimization_only125M_extrapolation'].items():
        components=[]
        for row in estimate['dimensions']:
            d=str(row['dimension']);observed=throughput['dimensions'][d]['five_update_seconds_by_thread_count'][threads]
            rate=sum(sorted(observed))/len(observed)/5
            steps=100 if d=='2' else 10
            assert steps==row['selected_cumulative_updates']
            seconds=rate*steps*125130657/2005000
            np.testing.assert_allclose(seconds,row['linear_optimization_only_seconds_at125130657rows'],atol=1e-10,rtol=0)
            components.append(seconds)
        np.testing.assert_allclose(sum(components),estimate['both_dimensions_serial_optimization_only_seconds'],atol=1e-10,rtol=0)
        reconstructed[threads]=sum(components)
    assert costs['selected_dose_estimate_limits']['not_a_complete_project_delivery_ETA']
    assert not costs['full125M_projected'] and not costs['final_test_queries_used']
    receipt={'status':'passed','utc':datetime.now(timezone.utc).isoformat(),
        'all56_plotted_endpoint_vectors_reconstructed_from14_audited_summaries':True,
        'provider_both_panels_reproduced':True,'figures':figures,
        'all_measured_cost_source_hashes_and_elapsed_seconds_checked':True,
        'selected_dose_serial_optimization_only_seconds':reconstructed,
        'frontier_plot_data_sha256':sha(folder/'plot-data.json'),
        'cost_summary_sha256':sha(C/'campaign-cost-summary-v1.json'),
        'scope':'Arithmetic/provenance review of existing audited results; no new quality estimates or full125M timing.',
        'seconds':time.monotonic()-started,'source_sha256':sha(Path(__file__)),
        'final_test_queries_used':False}
    with (C/'campaign-overview-review-v1.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps(receipt))
if __name__=='__main__':run()
