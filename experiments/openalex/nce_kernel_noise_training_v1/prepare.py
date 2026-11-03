"""Freeze training dose, primary comparisons and descriptive diagnostics before any fit."""
import ast
import subprocess
from common import *
from projection import qualify_geometry


def run():
    guard()
    assert not STUDY.exists() and not CODE.exists()
    source = Path(__file__).parent
    for p in source.glob('*.py'):
        ast.parse(p.read_text())
    for name,rec in read(source/'parent-source-provenance.json').items():
        assert sha256(source/name) == sha256(rec['source']) == rec['sha256']
    geometry = qualify_geometry()
    preflight = read(PREFLIGHT/'complete.json')
    review = read(PREFLIGHT/'post-preflight-review.json')
    assert review['status'] == 'passed' and review['complete_sha256'] == sha256(PREFLIGHT/'complete.json')
    assert all(row['status']=='passed' for row in preflight['cases'].values())
    forecast = preflight['forecast_eight100K_fits_seconds_50percent_plus600']
    assert time.time()+forecast+1800 < CAMPAIGN_END-60
    assert shutil.disk_usage(C).free >= 156*GIB
    roles()
    inputs = dict(read(PREFLIGHT/'contract.json')['input_sha256'])
    extra = [PREFLIGHT/'complete.json',PREFLIGHT/'post-preflight-review.json',PREFLIGHT/'contract.json',
             C/'support4m-refinement-v2/summary.json',C/'support4m-refinement-v2/result-audit.json',
             ROOT/'validation/query-metadata.json',C/'density-2m-v1/contract.json',C/'density-2m-v1/panel-audit.json',
             C/'density-2m-v1/reference_store_rows.u32.npy',C/'density-2m-v1/query_store_rows.u32.npy',
             C/'density-2m-v1/query_source_rows.u32.npy']
    from scoring import control_paths
    for d in [2,3]:
        for kind in ['direct300K','support4M']:
            path,folder = control_paths(d,kind)
            extra.append(path)
            for panel in ['original250k','density2m']:
                extra += list((folder/panel).glob('*.npy'))+[folder/panel/'score.json']
    for truth in [ROOT/'validation/source-truth',C/'density-2m-v1/source-truth']:
        extra += [truth/'complete.json']+list(truth.glob('*.npy'))
    for p in extra:
        inputs[str(p)] = sha256(p)
    for name,value in inputs.items():
        guard()
        assert sha256(name) == value
    dependencies = [C/name for name in ['priority-code-v1','native-local-cap-code-v1',
        'native-init-tsne-audit-code-v1','native-init-tsne-code-v2','nce-kernel-noise-cuda-code-v1']]
    for folder in dependencies:
        for name,value in read(folder/'manifest.json').items():
            assert sha256(folder/name) == value
    smoke = subprocess.run(['/home/enjalot/code/latent-basemap/.venv/bin/python','-c',
        'import common,projection,state,worker,scoring,watch; assert common.N==2000000'],
        cwd=source,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),
        capture_output=True,text=True,timeout=60)
    assert smoke.returncode == 0,smoke.stderr
    CODE.mkdir()
    for p in source.iterdir():
        if p.is_file() and p.suffix in ['.py','.json','.patch']:
            shutil.copy2(p,CODE/p.name)
    write_json(CODE/'manifest.json',{p.name:sha256(p) for p in sorted(CODE.iterdir())})
    STUDY.mkdir()
    plan = {'status':'registered_before_production','utc':now(),'cases':cases(),
        'scientific_intent_sha256':sha256(C/'nce-kernel-noise-intent-v1/intent.json'),
        'preflight_complete_sha256':sha256(PREFLIGHT/'complete.json'),
        'preflight_review_sha256':sha256(PREFLIGHT/'post-preflight-review.json'),
        'training': 'Byte-identical qualified state, objective, sampler and native model. Same2M p100 positives; unchanged Adam model lr.0003 and inherited300K optimizer; eta lr.001.',
        'positive_count':POS,'noise_pool_size_each':POOL,'noise_cartesian_terms':POOL**2,
        'noise_pairs_correlated':True,'m_does_not_change_sampled_vector_count':True,
        'parent_total_updates':300000,'additional_updates':100000,'milestones':[50000,100000],
        'primary_endpoint':100000,'early_quality_stopping_or_selection':False,
        'rolling_checkpoint_interval':5000,'preserved_milestone_checkpoints':[50000,100000],
        'projection':'Train raw neural head; infer original normalized-half convention in FP32. Fit uniform FP64 similarity to native300K training coordinates over all2M training anchors; reflection allowed, scale=sum singular values/centered sum squares; collapsed variance<=1e-20 or nonpositive scale gets identity scale1 and centroid translation. Apply to unseen references/queries, castFP32, then native-relative cap5 with inward FP32 rounding.',
        'projection_policy_refines_prior_intent_before_any_production_quality':True,
        'primary_candidates':'Eight final100K similarity-aligned cap5 maps.',
        'descriptive_only':'50K cap5 maps for dose curves; final100K raw maps for diagnosing cap effects. Neither selects a winner nor enters primary family.',
        'controls':['direct300K','support4M'],
        'metrics':['original_B15','original_B250','original_B2000','original_continuity',
                   'dense_B15','dense_B250','dense_B2000','dense_B16000','dense_continuity'],
        'bootstrap_family_size':234,'bootstrap_draws':100000,'bootstrap_seed':2026101826,
        'family_definition':'8 candidates x2 controls x9 metrics=144;4 kernel contrasts x9=36;4 noise contrasts x9=36;2 interactions x9=18. Total234 simultaneous Bonferroni percentile intervals.',
        'practical_screen':{'tight_metrics':[0,4],'minimum_gain_direct':.01,'minimum_gain_support4M':.005,
            'tight_family_lower_bound_must_be_positive':True,'other_seven_mean_differences_minimum':-.005,
            'both_recall_and_continuity_cohort_macros_minimum':-.01,'cohorts':['field','decade','type'],
            'minimum_cohort_count':20,'maximum_total_native_relative_movement':5.},
        'independent_audits':'Saved source/roles/hashes; all rows cap replay plus scalar witnesses; independent cross-moment alignment; exact per-query reductions and exhaustive rank witnesses; all100K bootstrap draws via explicit row indexing; post-fit optimizer checkpoint review.',
        'input_sha256':inputs,'dependency_manifests_sha256':{str(p):sha256(p/'manifest.json') for p in dependencies},
        'fit_CPU_threads':2,'score_CPU_threads':4,'independent_GPU_and_CPU_queues':True,
        'maximum_RSS_gib_per_worker':16,'host_available_floor_gib':16,'disk_free_floor_gib':150,
        'whole_device_limit_bytes':30000000000,'additional_storage_plan_gib':6,
        'fit_elapsed_cap_seconds':10800,'whole_deadline_timestamp':CAMPAIGN_END-60,
        'minimum_final_scoring_reserve_seconds':1800,'measured_fit_forecast_seconds':forecast,
        'all_old_studies_and_checkpoints_preserved':True,'final_test_queries_used':False,'full125M_projection_admitted':False,
        'scope':'Exploratory on reused development queries; no claim of untouched confirmation or exact finite-m KL.'}
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    write_json(STUDY/'preparation.json',{'status':'passed','utc':now(),'geometry_fixtures':geometry,
        'imports_passed':True,'all_bound_inputs_and_dependency_hashes_checked':True,'production_started':False})
    print(json.dumps(read(STUDY/'execution.json')))


if __name__ == '__main__':
    run()
