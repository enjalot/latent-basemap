"""Close three registered diagnostic bundles and admit PCA public reports."""
from pathlib import Path
from .manager_checkpoint_0808_v1 import ROOT, REPO, read, sha, bind, bound, execute, save
from .manager_figures_diagnostics_checkpoint_v1 import streamed_sha
from . import run_method_comparison_report_v3 as runner


def main():
    admission=ROOT/'reports/diagnostics-pca-jina-v1/manager-admission-v2.json';ad=read(admission)
    assert ad['status']=='admitted' and not ad['failures']
    review_path=ROOT/'reports/score-reviews/pca-jina-2m-diagnostics-independent-review-v1.json'
    assert sha(review_path)=='ec7f9eb2b6e14887e4fada70562b56e03df6f8fb1cbe4b8404532767de8687ee';review=read(review_path)
    assert review['status']=='passed' and not review['failures'] and review['test_queries_opened'] is False
    prior=read(ROOT/'reports/diagnostics-refresh-v1/manager-execution-closure-v1.json');rd=prior['executions'][0]['unchanged_dependencies'];pd=prior['executions'][1]['unchanged_dependencies']
    ex=[execute('manager-pca-jina-2m-diagnostics-independent-review-v1',rd)];cells=[]
    assert len(review['reviews'])==len(ad['cells'])==3
    for nr in review['reviews']:
        entry=next(e for e in ad['cells'] if (e['dataset_id'],e['method'])==(nr['dataset_id'],nr['method']))
        spec=bound(entry['input_spec']);job=bound(entry['scheduler_spec'])
        assert nr['training_rows']==spec['training_rows']==2_000_000
        assert nr['input']['path']==spec['output'] and streamed_sha(spec['output'])==nr['input']['sha256']
        assert nr['geometry_queries_replayed']==4096 and nr['geometry_K_values']==[5,15,50,100,250,500,1000]
        assert nr['source_query_vectors_bit_exact'] is True
        assert [p['rows'] for p in nr['collapse_panels']]==[2_000_000,1_000_000,6_000_000]
        prod=execute(job['id'],pd,entry['scheduler_spec']);assert prod['receipt']==nr['execution_review']['job'];ex.append(prod)
        cells.append({'dataset_id':nr['dataset_id'],'method':nr['method'],'training_rows':2_000_000,'diagnostic_output':nr['input'],'producer_execution_receipt':prod['receipt'],'independent_review':bind(review_path)})
    save(ROOT/'reports/diagnostics-pca-jina-v1/manager-execution-closure-v1.json',{'schema':'manager-diagnostics-execution-closure-v1','producer_admission':bind(admission),'independent_review':bind(review_path),'cells':cells,'executions':ex,'test_queries_opened':False})

    rp=ROOT/'reports/method-comparison/draft-inputs/monet-dino-pca768-2m-three-method-development-report-v1.request.json';assert sha(rp)=='690120479ed26b10e44773194cfdd2236222fe39217af577da93ae1a2ee574fe'
    request=read(rp);bp=Path(request['input_bundle']['path']);assert bind(bp)==request['input_bundle'];bundle,registration,cells=runner.validate_bundle(bp,load_values=False)
    prior_path=ROOT/'reports/method-comparison/draft-inputs/wiki-fineweb-2m-development-report-manager-admission-v2.json';prior=read(prior_path);deps=prior['qualified_source_sha256'];assert all(sha(REPO/k)==v for k,v in deps.items())
    assert bundle['dataset_id']==request['dataset_id']=='monet-dino-pca768' and bundle['training_rows']==request['training_rows']==2_000_000
    assert set(bundle['methods'])==set(request['methods'])=={'N2','U2-d','U2-n60'} and len(cells)==3
    assert request['bootstrap']=={'replicates':2000,'seed':20261019,'resampling_unit':'audited query identity family'}
    assert bundle['reporting_registration']['sha256']=='59d55f7b5762fb23c07405301a9b117a3feeecada95fb55123185d7de7f3ca7c'
    board=read(ROOT/'reviews.json')
    for cell in bundle['cells']:
        accepted=next(c for c in board['cells'] if (c['dataset'],c['size'],c['method'])==('monet-dino-pca768',2_000_000,cell['method']))
        assert accepted['accepted_public_panels']==6 and cell['execution_review']['path']==accepted['public_execution_review']
        review=bound(cell['execution_review']);assert review['status']=='passed' and not review['failures']
        aa={(x['summary']['path'],x['summary']['sha256']) for x in review['panels']};bb={(x['summary']['path'],x['summary']['sha256']) for x in cell['panels']}
        assert aa==bb and len(aa)==6 and set(cell['query_roles'])=={'dev_queries','fitted_train_prefix4096'}
    job=bound(request['scheduler_spec']);assert job['argv']==[str(REPO/'.venv/bin/python'),'-m','experiments.benchmark_20261019.run_method_comparison_report_v3','--input-bundle',str(bp),'--output',request['expected_output']]
    assert (job['threads'],job['memory_gib'],job['seconds'],job['gpu'],job['is_fit'])==(2,1,900,False,False)
    assert job['disk_gib']<=.05 and job['expected_outputs']==[request['expected_output']] and not Path(request['expected_output']).exists() and not (ROOT/'jobs'/job['id']).exists()
    output=ROOT/'reports/method-comparison/draft-inputs/pca768-2m-development-report-manager-admission-v1.json'
    data={'schema':'benchmark-method-report-manager-admission-v1','jobs':[{'dataset_id':'monet-dino-pca768','training_rows':2_000_000,'methods':bundle['methods'],'bundle':request['input_bundle'],'scheduler_spec':request['scheduler_spec'],'claim_scope':'registered_comparison'}],'qualified_source_sha256':deps,'metadata_consumer':'run_method_comparison_report_v3.validate_bundle(load_values=False)','request':bind(rp),'prior_qualified_admission':bind(prior_path),'score_values_read':False,'final_independent_output_review_required':True}
    save(output,data);data=read(output);data['status']='admitted';output.write_text(__import__('json').dumps(data,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':main()
