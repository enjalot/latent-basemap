"""Close PCA development reports against qualified numerical review and source receipts."""
from .manager_checkpoint_0808_v1 import ROOT, REPO, read, sha, bind, bound, execute, save

def main():
    folder=ROOT/'reports/method-comparison/draft-inputs'
    admission_path=folder/'pca768-2m-development-report-manager-admission-v1.json'
    assert sha(admission_path)=='de35f56de66f7ba5d89f7fc6046d5aabcd862843486f3d6014c5fd9ed2713dba'
    ad=read(admission_path);assert ad['status']=='admitted' and not ad['failures']
    review_path=folder/'monet-dino-pca768-2m-three-method-development-report-v1-independent-review-v1.json'
    review=read(review_path);assert review['status']=='passed' and not review.get('failures')
    assert review['dataset_id']=='monet-dino-pca768' and review['training_rows']==2000000
    assert review['methods']==['N2','U2-d','U2-n60'] and review['fitted_dev_gaps_checked']==9
    assert review['paired_budget_effects_checked']==36 and review['paired_supported_cohort_effects_checked']==288
    assert review['cohort_dimensions']==['source_collection'] and review['test_queries_or_vectors_opened'] is False
    assert review['manager_admission']==bind(admission_path)
    assert review['report']['sha256']=='0822ad2ccc0c0969a8fffd782220f37eab9f10316baeb2f845d4ac3adfd2c6a7'
    bound(review['report'])
    deps=ad['qualified_source_sha256'];base='experiments/benchmark_20261019/'
    rd={**deps,base+'review_development_reports.py':'a78726c87992316704d1522eec04e356fec70c8e993d47f2b7f3cc76ad8cfd1e',base+'review_method_comparison_report_output_v2.py':'9fb771f7122a655e674415cfe0951fb7fc1c6385b06995242832a19a883d3802'}
    ex=[execute('monet-dino-pca768-2m-three-method-development-report-v1',deps,ad['jobs'][0]['scheduler_spec']),execute('monet-dino-pca768-2m-three-method-development-report-v1-independent-review-v1',rd)]
    save(folder/'monet-dino-pca768-2m-three-method-development-manager-execution-closure-v1.json',{'schema':'manager-method-comparison-execution-closure-v1','dataset':'monet-dino-pca768','training_rows':2000000,'methods':review['methods'],'independent_review':bind(review_path),'report':review['report'],'manager_admission':bind(admission_path),'executions':ex,'paired_budget_effects_checked':36,'fitted_dev_gaps_checked':9,'paired_supported_cohort_effects_checked':288,'source_vectors_or_test_coordinates_opened':False,'scope':'Fixed-model pointwise development/fitted reports with eight supported source collection groups. The request annotation single_source_collection=true was incorrect; numerical report used the actual source_collection labels. Unsupported groups remain explicit; no request or numerical output was altered.'})

if __name__=='__main__':main()
