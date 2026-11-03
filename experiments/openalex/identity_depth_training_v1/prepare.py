"""Admit four fixed depth fits only after full CUDA qualification and a measured time gate."""
import ast
import subprocess
from common import *
from projection import qualify_geometry


def run():
    guard();assert not STUDY.exists() and not CODE.exists()
    source=Path(__file__).parent
    for p in source.glob('*.py'):ast.parse(p.read_text())
    for name,rec in read(source/'parent-source-provenance.json').items():
        assert sha256(source/name)==rec['sha256']
        assert sha256(rec['source'])==rec.get('source_sha256',rec['sha256'])
    preflight=read(PREFLIGHT/'complete.json');review=read(PREFLIGHT/'post-preflight-review.json')
    assert review['status']=='passed' and review['complete_sha256']==sha256(PREFLIGHT/'complete.json')
    assert all(r['status']=='passed' for r in preflight['cases'].values()) and len(preflight['cases'])==4
    qualification_plan=read(PREFLIGHT/'contract.json')
    intended=qualification_plan['intended_production']
    assert qualification_plan['cases']==cases() and intended['additional_updates']==100000
    assert intended['family_size']==144 and intended['bootstrap_seed']==2026101834
    forecast=preflight['forecast_four100K_fits_seconds_50percent_plus600']
    assert forecast==review['forecast_four100K_seconds']
    assert forecast<10800,'Measured forecast exceeds maximum fit window'
    assert time.time()+forecast+1200<CAMPAIGN_END-60,'Measured forecast plus scoring reserve exceeds campaign'
    assert shutil.disk_usage(C).free>=153*GIB
    geometry=qualify_geometry();roles()
    inputs=dict(qualification_plan['input_sha256'])
    extra=[PREFLIGHT/'complete.json',PREFLIGHT/'post-preflight-review.json',PREFLIGHT/'contract.json',
           C/'support4m-refinement-v2/summary.json',C/'support4m-refinement-v2/result-audit.json',
           ROOT/'validation/query-metadata.json',C/'density-2m-v1/contract.json',C/'density-2m-v1/panel-audit.json',
           C/'density-2m-v1/reference_store_rows.u32.npy',C/'density-2m-v1/query_store_rows.u32.npy',
           C/'density-2m-v1/query_source_rows.u32.npy']
    from scoring import control_paths
    controls=[]
    for d in [2,3]:
        controls.extend(control_paths(d,kind) for kind in ['direct300K','support4M'])
        for kernel in ['native','student']:
            path,folder=control_paths(d,'matchedSmaller',kernel)
            controls.append((path,folder))
            receipt=read(folder.parent/'complete.json')
            assert receipt['status']=='complete' and receipt['milestone']==100000 and receipt['primary_endpoint']
            assert receipt['case']['name']==f'{d}d-{kernel}-high' and receipt['case']['m']==500.
            extra += [folder.parent/'complete.json',path.parent/'complete.json']
    for path,folder in controls:
        extra.append(path)
        for panel in ['original250k','density2m']:
            extra += list((folder/panel).glob('*.npy'))+[folder/panel/'score.json']
    for truth in [ROOT/'validation/source-truth',C/'density-2m-v1/source-truth']:
        extra += [truth/'complete.json']+list(truth.glob('*.npy'))
    for p in extra:inputs[str(p)]=sha256(p)
    for p,value in inputs.items():guard();assert sha256(p)==value
    dependencies=[C/name for name in ['priority-code-v1','native-local-cap-code-v1','native-init-tsne-audit-code-v1',
        'native-init-tsne-code-v2','identity-depth-cuda-code-v1','nce-kernel-noise-training-code-v1']]
    for folder in dependencies:
        for name,value in read(folder/'manifest.json').items():assert sha256(folder/name)==value
    smoke=subprocess.run(['/home/enjalot/code/latent-basemap/.venv/bin/python','-c',
        'import common,projection,state,worker,scoring,watch,checkpoint_audit,depth_analysis; assert common.N==2000000 and len(common.cases())==4'],
        cwd=source,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),capture_output=True,text=True,timeout=60)
    assert smoke.returncode==0,smoke.stderr
    CODE.mkdir()
    for p in source.iterdir():
        if p.is_file() and p.suffix in ['.py','.json','.patch']:shutil.copy2(p,CODE/p.name)
    write_json(CODE/'manifest.json',{p.name:sha256(p) for p in sorted(CODE.iterdir())})
    STUDY.mkdir()
    plan={'status':'registered_before_production','utc':now(),'cases':cases(),
        'scientific_intent_sha256':sha256(PREFLIGHT/'contract.json'),
        'preflight_complete_sha256':sha256(PREFLIGHT/'complete.json'),
        'preflight_review_sha256':sha256(PREFLIGHT/'post-preflight-review.json'),
        'training':'Qualified byte-identical deep state, original NCE step/sampler/objective and identity insertion. Same2M p100 positives and m500; same300K native parents and normalizer initialization as matching smaller arms.',
        'architecture':'Add4196352 parameters with a2048x2048 identity affine/ReLU before the original readout. Original Adam/scaler state preserved; adapter and normalizer moments start empty.',
        'clipping_limit':'All model gradients enter the global norm1 clip, including new parameters; eta remains unclipped. Added depth therefore also changes optimizer dynamics.',
        'positive_count':POS,'noise_pool_size_each':POOL,'noise_cartesian_terms':POOL**2,'noise_pairs_correlated':True,
        'parent_total_updates':300000,'additional_updates':100000,'milestones':[50000,100000],
        'primary_endpoint':100000,'early_quality_stopping_or_selection':False,
        'rolling_checkpoint_interval':5000,'preserved_milestone_checkpoints':[50000,100000],
        'projection':'Same smaller-model rule: FP32 inference on normalized-half input; all2M training-only uniform FP64 similarity to native300K, reflection allowed; apply then castFP32 and cap native-relative movement at5 with inward rounding. Degenerate centered variance<=1e-20 or nonpositive scale uses identity scale1 and centroid translation.',
        'primary_candidates':'Four final100K similarity-aligned cap5 maps.',
        'descriptive_only':'50K bounded maps and final100K raw heads; no winner selection from either.',
        'controls':['direct300K','support4M','matchedSmaller'],
        'matching_rule':'Smaller100K NCE with identical kernel, dimension, m500, parent, positives, sampler seed and model-parameter learning rate.',
        'metrics':['original_B15','original_B250','original_B2000','original_continuity','dense_B15','dense_B250','dense_B2000','dense_B16000','dense_continuity'],
        'bootstrap_family_size':144,'bootstrap_draws':100000,'bootstrap_seed':2026101834,
        'family_definition':'4candidates*3controls*9metrics=108;2deep kernel contrasts*9=18;2architecture/kernel interactions*9=18. Total144 simultaneous Bonferroni percentile intervals.',
        'practical_screen':{'tight_metrics':[0,4],'minimum_gain_direct':.01,'minimum_gain_support4M':.005,
            'minimum_gain_matched_smaller':.005,'tight_family_lower_bound_must_be_positive':True,
            'other_seven_mean_differences_minimum':-.005,'both_recall_and_continuity_cohort_macros_minimum':-.01,
            'cohorts':['field','decade','type'],'minimum_cohort_count':20,'maximum_total_native_relative_movement':5.},
        'independent_audits':'Immutable checkpoints: finite states, typed digests, all original/adapter/eta counters; all-row cap replay and scalar witnesses; cross-moment alignment; metric reductions and exhaustive rank witnesses; all100K paired draws explicitly replayed; all144 mean contrasts and12 control screens recomputed.',
        'input_sha256':inputs,'dependency_manifests_sha256':{str(p):sha256(p/'manifest.json') for p in dependencies},
        'fit_CPU_threads':2,'score_CPU_threads':4,'independent_GPU_and_CPU_queues':True,
        'maximum_RSS_gib_per_worker':16,'host_available_floor_gib':16,'disk_free_floor_gib':150,
        'whole_device_limit_bytes':30000000000,'additional_storage_plan_gib':3,
        'fit_elapsed_cap_seconds':10800,'whole_deadline_timestamp':CAMPAIGN_END-60,
        'minimum_final_scoring_reserve_seconds':1200,'measured_fit_forecast_seconds':forecast,
        'all_old_studies_and_checkpoints_preserved':True,'final_test_queries_used':False,'full125M_projection_admitted':False,
        'scope':'Adaptively proposed after partial smaller-model results; reused development queries; no untouched confirmation or pure capacity attribution.'}
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    write_json(STUDY/'preparation.json',{'status':'passed','utc':now(),'geometry_fixtures':geometry,
        'imports_passed':True,'all_bound_inputs_and_dependency_hashes_checked':True,'production_started':False})
    comparison=Path('/home/enjalot/code/latent-basemap/experiments/openalex/comparison.json')
    saved=read(comparison);campaign=saved['fidelity_campaign'];assert 'identity_depth_training' not in campaign
    campaign['storage_plan_gib_with_registered_followups']+=3
    campaign['identity_depth_training']={'status':'prepared_not_launched','root':str(STUDY),'code':str(CODE),
        **read(STUDY/'execution.json'),'additional_storage_plan_gib':3,'production_admitted':False,
        'measured_fit_forecast_seconds':forecast,'final_test_queries_used':False}
    write_json(comparison,saved)
    print(json.dumps(read(STUDY/'execution.json')))


if __name__=='__main__':run()
