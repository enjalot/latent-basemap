"""Freeze four continuation branches, qualification and the126-contrast analysis."""
import ast
import subprocess
from common import *
from projection import qualify_geometry
from schedule import qualify_schedule


def run():
    guard();assert not STUDY.exists() and not CODE.exists()
    intent_path=C/'nce-weight-continuation-intent-v1/intent.json'
    assert sha256(intent_path)=='43681bb75e08d3bd486c5d7fa4cfcc11b2a3f7368481a00d9957a1d6c39466cf'
    intent=read(intent_path)
    assert len(cases())==4 and intent['family_size']==126
    source=Path(__file__).parent
    for path in source.glob('*.py'):ast.parse(path.read_text())
    prior=read(PARENT/'contract.json')
    inputs=dict(prior['input_sha256'])
    inputs.update(intent['input_sha256'])
    inputs[str(intent_path)]=sha256(intent_path)
    from scoring import control_paths
    for d,kernel in [(2,'native'),(3,'student')]:
        path,folder=control_paths(d,'matchedParent100K',kernel)
        for p in [path,folder/'metrics.f64.npy',folder.parent/'complete.json',*folder.rglob('*.npy'),*folder.rglob('*.json')]:
            inputs[str(p)]=sha256(p)
    for p,value in inputs.items():
        guard();assert sha256(p)==value,p
    dependencies=dict(prior['dependency_manifests_sha256'])
    dependencies[str(PARENT_CODE)]=sha256(PARENT_CODE/'manifest.json')
    for folder,value in dependencies.items():
        assert sha256(Path(folder)/'manifest.json')==value
        for fn,h in read(Path(folder)/'manifest.json').items():assert sha256(Path(folder)/fn)==h
    roles();geometry=qualify_geometry();schedule=qualify_schedule()
    unchanged=['objective.py','math_oracle.py','affinity_positive_sampler.py','native.py','frozen_mlp.py','gpu.py','gpu_watch.py','safe_gpu_lease.py','totalcap.py','projection.py']
    for fn in unchanged:assert sha256(source/fn)==sha256(PARENT_CODE/fn)
    # Enforce that the state edit is only the registered weight lookup.
    expected=(PARENT_CODE/'state.py').read_text().replace('from common import N, POS, POOL','from common import N, POS, POOL\nfrom schedule import loss_m')
    expected=expected.replace("self.case['kernel'], self.case['m'])","self.case['kernel'], loss_m(self.case['schedule'], self.completed))")
    assert (source/'state.py').read_text()==expected
    for fn in ['worker.py','watch.py']:
        literals=[n.value for n in ast.walk(ast.parse((source/fn).read_text())) if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value.startswith('admit_fixed_')]
        assert literals==['admit_fixed_four_case_weight_continuation']
    imports=[
        'import common,state,rebind,worker,qualification,qualification_watch; assert len(common.cases())==4; assert common.CODE.name=="nce-weight-continuation-code-v1"; assert state.__file__.startswith(str(common.Path.cwd()))',
        'import common,scoring,checkpoint_audit,continuation_analysis; assert common.STUDY.name=="nce-weight-continuation-v1"']
    for line in imports:
        smoke=subprocess.run(['/home/enjalot/code/latent-basemap/.venv/bin/python','-c',line],cwd=source,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),capture_output=True,text=True,timeout=60)
        assert smoke.returncode==0,smoke.stderr
    CODE.mkdir();STUDY.mkdir();Q.mkdir()
    for p in source.glob('*.py'):shutil.copy2(p,CODE/p.name)
    write_json(CODE/'manifest.json',{p.name:sha256(p) for p in sorted(CODE.iterdir())})
    plan={'status':'registered_before_qualification_and_production','utc':now(),'cases':cases(),
        'intent_sha256':sha256(intent_path),'intent':intent,'input_sha256':inputs,
        'dependency_manifests_sha256':dependencies,'scientific_state_changed_only_by_registered_weight_lookup':True,
        'parent_NCE_successful_updates':100000,'additional_updates':100000,'milestones':[150000,200000],
        'primary_endpoint':200000,'original_model_optimizer_total_at_primary':500000,
        'projection':prior['projection'],'metrics':prior['metrics'],
        'controls':['direct300K','support4M','matchedParent100K'],
        'bootstrap_family_size':126,'bootstrap_draws':100000,'bootstrap_seed':2026101840,
        'family_definition':'Four candidates x three controls x nine metrics=108; two anneal-minus-constant x nine=18.',
        'practical_screen':{**prior['practical_screen'],'minimum_gain_matched_parent':.005},
        'fixed_LR':True,'normalizer_and_all_optimizer_moments_preserved':True,
        'rolling_checkpoint_interval':5000,'all_final_tests_sealed':True,
        'same_sampler_draws_across_schedules':True,'qualification_uses_full_2M_inputs':True,
        'qualification_timing_warmup':32,'qualification_timed_updates_per_case':512,
        'additional_storage_plan_gib':3,'allocation_shared_across_qualification_and_production':True,
        'whole_deadline_timestamp':CAMPAIGN_END-60,'fit_deadline_timestamp':CAMPAIGN_END-1260,
        'whole_device_limit_bytes':30000000000,'disk_free_floor_gib':150,'host_available_floor_gib':16,
        'fit_CPU_threads':2,'score_CPU_threads':4,'independent_GPU_and_CPU_queues':True,
        'no_automatic_extension':True,'final_test_queries_used':False,'full125M_projected':False,
        'scope':'Adaptive exploratory continuation on reused development queries; neither fresh confirmation nor a pure kernel comparison.'}
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    write_json(STUDY/'preparation.json',{'status':'passed','utc':now(),'all_inputs_and_dependencies_rehashed':True,
        'unchanged_science_modules':unchanged,'state_source_change_exact':True,'separate_worker_imports_passed':True,
        'geometry_fixtures':geometry,'schedule_fixtures':schedule,'qualification_started':False})
    print(json.dumps(read(STUDY/'execution.json')))


if __name__=='__main__':run()
