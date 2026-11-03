"""Register depth/state qualification before any new CPU update or CUDA work."""
import ast
import subprocess
from common import *


def run():
    guard()
    assert not STUDY.exists() and not CODE.exists()
    source=Path(__file__).parent
    for p in source.glob('*.py'):ast.parse(p.read_text())
    for name,v in read(source/'parent-source-provenance.json').items():
        assert sha256(source/name)==v['copied_sha256']
        assert sha256(v['source'])==v['source_sha256']
    feasibility=C/'identity-depth-feasibility-v2'
    assert read(feasibility/'complete.json')['status']=='passed'
    assert read(feasibility/'post-feasibility-review.json')['complete_sha256']==sha256(feasibility/'complete.json')
    inputs=dict(read(ORIGINAL/'contract.json')['input_sha256'])
    more=[ORIGINAL/'contract.json',ORIGINAL/'complete.json',ORIGINAL/'post-preflight-review.json',
          feasibility/'complete.json',feasibility/'post-feasibility-review.json',
          C/'nce-kernel-noise-training-v1/contract.json',
          C/'support4m-refinement-v2/contract.json',C/'support4m-refinement-v2/result-audit.json',
          Path('/home/enjalot/code/latent-labs/research/reviews/2026-10-17-net2net-source-audit.json')]
    for p in more:inputs[str(p)]=sha256(p)
    for p,v in inputs.items():guard();assert sha256(p)==v,p
    smoke=subprocess.run(['/home/enjalot/code/latent-basemap/.venv/bin/python','-c',
        'import common,state,worker,watch,cpu_optimizer_check,identity_checks'],cwd=source,
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),
        capture_output=True,text=True,timeout=60)
    assert smoke.returncode==0,smoke.stderr
    STUDY.mkdir();CODE.mkdir()
    for p in source.iterdir():
        if p.is_file() and p.suffix in ['.py','.json','.patch']:shutil.copy2(p,CODE/p.name)
    write_json(CODE/'manifest.json',{p.name:sha256(p) for p in sorted(CODE.iterdir())})
    plan={
        'status':'registered_before_new_optimizer_or_CUDA_qualification','utc':now(),
        'previous_goal_turn_classification':'progress: completed affinity review and library/record updates',
        'hypothesis':'An extra identity-initialized trainable2048-wide layer can improve direct neural fitting at equal objective and successful-update dose.',
        'evidence_motivating_test':'First native-low/high NCE actual training anchors already lag short globaltSNE; unseen insertion alone is insufficient. This does not prove a capacity ceiling.',
        'adaptivity':'Designed after partial smaller-model NCE quality. All four depth candidates, controls and doses are fixed prospectively for this follow-up; reused development data are not independent confirmation.',
        'cases':cases(),'training_rows':N,'positive_count':POS,'noise_pool_size_each':POOL,
        'noise_pair_terms':POOL*POOL,'expected_resident_tensor_bytes':10272000000,
        'NCE_ratio':500,'ratio_reason':'Hold the high prior fixed across both kernels and both dimensions; its existing actual-anchor result improves over native but remains far below tSNE. No claim of an optimum.',
        'architecture':'Add2048x2048 identity affine plusReLU between the native up-ReLU output and its original readout; adds4196352 parameters.',
        'input_preprocessing':'Reuse exact original FP32-normalized thenFP16 feature convention and the existing1026 fixed witnesses.',
        'initialization':'Original300K native model, Adam moments/counters and scaler preserved; eta initialized identically to smaller NCE arms; new adapter Adam moments empty.',
        'optimizer_groups':{'original':{'lr':.0003,'weight_decay':.01,'initial_step':300000},
                            'eta':{'lr':.001,'weight_decay':0.,'initial_step':0},
                            'adapter':{'lr':.0003,'weight_decay':.01,'initial_step':0}},
        'gradient_clip':'Global norm1 across all model parameters; eta remains unclipped. Added parameters change this norm, so this is an architecture-plus-optimization comparison, not pure capacity.',
        'CPU_optimizer_qualification':'Preserve every inherited optimizer byte at insertion, separate original/eta/adapter counters, and finite changed adapter parameters after one training-witness update.',
        'CUDA_identity_qualification':'All1026 initial FP32 andFP16AMP outputs exact; FP32 loss/original-gradient witnesses agree before clipping; added weight and bias gradients finite and nonzero; complete serialized state unchanged by check.',
        'CUDA_objective_qualification':'Actual initial coordinates versus independent scalarFP64 loss and CPUFP64 coordinate/eta gradients.',
        'continuous_vs_resume':'Full2M resident inputs;4 successful updates versus2 plus disk plus2 in a fresh process; typed digest includes every model/optimizer/scaler/RNG/counter value.',
        'timing':'Fresh parent for each case;32 warmup plus256 timed successful updates; all qualification updates discarded.',
        'production_forecast':'Four100K fits:1.5 times the sum of timed seconds scaled100000/256, plus600seconds overhead; production separately gated with at least600seconds additional scoring reserve.',
        'intended_production':{'additional_updates':100000,'descriptive_milestone':50000,'primary_endpoint':100000,
            'primary_map':'Training-only uniform similarity alignment to native300K, then native-relative cap5; exactly the smaller-model rule.',
            'raw_final_heads':'Descriptive only',
            'controls':['matching smaller high-ratio NCE100K','direct native300K','retained4M-support affine'],
            'family_size':144,'family_accounting':'4candidates*3controls*9metrics=108;2deep kernel contrasts*9=18;2architecture/kernel interactions*9=18.',
            'bootstrap_resamples':100000,'bootstrap_seed':2026101834,
            'screen':'Both tight gains>=.005 versus matching smaller model and4M,>=.01 versus native, with positive family95lower; all other seven means>=-.005; all recall/continuity cohort macros>=-.01; all native-relative movement<=5.',
            'control_selection':'Same kernel, dimension and high ratio; no selection among smaller endpoints.',
            'final_test_queries_used':False},
        'input_sha256':inputs,'CPU_threads':2,'maximum_RSS_gib':16,
        'host_available_floor_gib':16,'disk_free_floor_gib':150,'whole_device_limit_bytes':30000000000,
        'active_qualification_elapsed_cap_seconds':1200,'minimum_remaining_campaign_seconds_to_start':7200,
        'campaign_deadline_timestamp':DEADLINE,'GPU_dependency':str(C/'nce-kernel-noise-training-v1/fit-launch.json'),
        'GPU_wait':'Require previous GPU worker actualPID/start-ticks exit and complete fit receipt, then acquire both shared locks. Unrelated CPU scoring does not gate.',
        'additional_storage_plan_gib':1.25,'production_fit_admitted':False,
        'development_or_final_queries_used_for_qualification':False,'final_test_queries_used':False}
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    write_json(STUDY/'preparation.json',{'status':'passed','utc':now(),'all_bound_inputs_and_copied_sources_rehashed':True,
        'import_smoke_passed':True,'CUDA_used':False,'production_admitted':False,'final_test_queries_used':False})
    comparison=Path('/home/enjalot/code/latent-basemap/experiments/openalex/comparison.json')
    saved=read(comparison);campaign=saved['fidelity_campaign']
    assert 'identity_depth_CUDA' not in campaign
    campaign['storage_plan_gib_with_registered_followups']+=1.25
    campaign['identity_depth_CUDA']={'status':'registered_for_CPU_optimizer_qualification','root':str(STUDY),'code':str(CODE),
        **read(STUDY/'execution.json'),'additional_storage_plan_gib':1.25,'GPU_qualification_admitted':False,
        'production_admitted':False,'final_test_queries_used':False}
    write_json(comparison,saved)
    print(json.dumps(read(STUDY/'execution.json')))


if __name__=='__main__':run()
