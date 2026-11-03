"""Recover only the pre-GPU admission-label mismatch; retain all science and deadlines."""
import ast
import subprocess
from common import *

OLD=C/'identity-depth-training-v1'
OLD_CODE=C/'identity-depth-training-code-v1'


def exited(j):
    p=Path(f'/proc/{j["pid"]}/stat')
    if not p.exists():return True
    f=p.read_text().rsplit(')',1)[1].split()
    return f[19]!=str(j['start_ticks']) or f[0]=='Z'


def run():
    guard();assert not STUDY.exists() and not CODE.exists()
    terminal=read(OLD/'terminal.json');assert terminal['status']=='incomplete' and terminal['all_workers_exited']
    assert terminal['returncodes']=={'fit':1,'score':1}
    assert 'admit_fixed_eight_case_production' in read(OLD/'fit-error.json')['traceback']
    for fn in ['launch.json','fit-launch.json','score-launch.json']:assert exited(read(OLD/fn))
    assert not list(OLD.rglob('*.pt')) and not (OLD/'fits').exists()
    plan=read(OLD/'contract.json');oldex=read(OLD/'execution.json');window=read(OLD/'window.json')
    assert sha256(OLD/'contract.json')==oldex['contract_sha256']
    assert sha256(OLD_CODE/'manifest.json')==oldex['manifest_sha256']
    for fn,digest in read(OLD_CODE/'manifest.json').items():assert sha256(OLD_CODE/fn)==digest
    assert plan['cases']==cases() and plan['additional_updates']==100000 and plan['bootstrap_family_size']==144
    assert time.time()+plan['measured_fit_forecast_seconds']<window['fit_deadline_timestamp']
    assert time.time()+plan['measured_fit_forecast_seconds']+1200<window['deadline_timestamp']
    assert sha256(PREFLIGHT/'post-preflight-review.json')==plan['preflight_review_sha256']
    assert read(PREFLIGHT/'post-preflight-review.json')['status']=='passed'
    source=Path(__file__).parent
    prov=read(source/'recovery-source-provenance.json')
    assert sorted(k for k,v in prov.items() if v['changed'])==['common.py','worker.py']
    for fn,rec in prov.items():
        assert sha256(rec['source'])==rec['source_sha256'] and sha256(source/fn)==rec['sha256']
    # Exact semantic diff: only output paths and the mismatched admission literal.
    assert (source/'worker.py').read_text()==(OLD_CODE/'worker.py').read_text().replace(
        'admit_fixed_eight_case_production','admit_fixed_four_case_depth_production',1)
    assert (source/'common.py').read_text()==(OLD_CODE/'common.py').read_text().replace(
        'identity-depth-training-v1','identity-depth-training-v2',1).replace(
        'identity-depth-training-code-v1','identity-depth-training-code-v2',1)
    for fn in ['worker.py','watch.py']:
        tree=ast.parse((source/fn).read_text())
        literals=[n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value.startswith('admit_fixed_')]
        assert literals==['admit_fixed_four_case_depth_production'],(fn,literals)
    for p in source.glob('*.py'):ast.parse(p.read_text())
    for p,value in plan['input_sha256'].items():guard();assert sha256(p)==value
    roles()
    # Exercise the actual separate worker import paths; scoring intentionally changes helper search order.
    for imports in [
        'import common,worker,state; assert common.STUDY.name=="identity-depth-training-v2" and len(common.cases())==4; assert state.__file__.startswith(str(common.Path.cwd()))',
        'import common,scoring,checkpoint_audit,depth_analysis; assert common.STUDY.name=="identity-depth-training-v2" and len(common.cases())==4']:
        smoke=subprocess.run(['/home/enjalot/code/latent-basemap/.venv/bin/python','-c',imports],
            cwd=source,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),capture_output=True,text=True,timeout=60)
        assert smoke.returncode==0,smoke.stderr
    CODE.mkdir();STUDY.mkdir()
    for p in source.iterdir():
        if p.is_file() and p.suffix in ['.py','.json','.patch']:shutil.copy2(p,CODE/p.name)
    write_json(CODE/'manifest.json',{p.name:sha256(p) for p in sorted(CODE.iterdir())})
    inputs=dict(plan['input_sha256'])
    for fn in ['contract.json','execution.json','window.json','decision.json','terminal.json','fit-error.json','score-error.json']:
        inputs[str(OLD/fn)]=sha256(OLD/fn)
    plan.update(status='recovery_registered_before_training',utc=now(),input_sha256=inputs,
        recovery_of=str(OLD),recovery_reason='Pre-GPU decision-label mismatch; worker expected old eight-case label.',
        recovery_changes='Worker admission literal and output/version paths only; qualified state, objective, dose, scoring and controls byte-identical.',
        inherited_original_window_sha256=sha256(OLD/'window.json'),
        inherited_fit_deadline_timestamp=window['fit_deadline_timestamp'],
        inherited_whole_deadline_timestamp=window['deadline_timestamp'],
        additional_storage_plan_gib=3,additional_storage_newly_reserved_gib=0,
        storage_accounting='Share the existing3GiB depth-production reservation across v1 and v2; failed v1 has no checkpoint or map outputs.')
    plan['dependency_manifests_sha256'][str(OLD_CODE)]=sha256(OLD_CODE/'manifest.json')
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    write_json(STUDY/'preparation.json',{'status':'passed','utc':now(),'actual_failed_workers_exited':True,
        'no_previous_GPU_training_or_checkpoints':True,'source_diff_and_admission_literal_checks_passed':True,
        'actual_worker_and_scorer_process_imports_passed':True,'all_original_inputs_rehashed':True,
        'qualified_math_state_sampler_projection_and_scoring_byte_identical':True,
        'original_deadlines_and_shared3GiB_allocation_retained':True,'production_started':False})
    comparison=Path('/home/enjalot/code/latent-basemap/experiments/openalex/comparison.json')
    saved=read(comparison);campaign=saved['fidelity_campaign']
    assert abs(campaign['storage_plan_gib_with_registered_followups']-361.03)<1e-9
    prior=campaign['identity_depth_training'];assert prior['root']==str(OLD)
    prior.update(status='failed_before_GPU_admission',terminal_sha256=sha256(OLD/'terminal.json'),
        failure='Old eight-case admission label retained in worker; no GPU training or checkpoints.')
    campaign['identity_depth_training']={'status':'recovery_prepared_not_launched','root':str(STUDY),'code':str(CODE),
        **read(STUDY/'execution.json'),'additional_storage_plan_gib':3,'additional_storage_newly_reserved_gib':0,
        'prior_attempts':[prior],'production_admitted':False,'measured_fit_forecast_seconds':plan['measured_fit_forecast_seconds'],
        'original_deadlines_retained':True,'final_test_queries_used':False}
    write_json(comparison,saved)
    print(json.dumps(read(STUDY/'execution.json')))


if __name__=='__main__':run()
