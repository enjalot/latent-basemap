"""Reuse audited inputs and state; one fixed additional8,000update dose."""
import ast,subprocess
from common import *

def run():
    guard();assert not STUDY.exists() and not CODE.exists()
    parent=C/'residual-teacher-preflight-v1';parent_code=C/'residual-teacher-preflight-code-v1'
    assert read(parent/'terminal.json')['status']=='complete' and read(parent/'independent-audit.json')['status']=='passed'
    assert read(parent/'visual-review.json')['status']=='passed'
    for name in ['launch.json','worker-launch.json']:
        identity=read(parent/name);p=Path('/proc',str(identity['pid']),'stat')
        assert not p.exists() or p.read_text().rsplit(')',1)[1].split()[19]!=str(identity['start_ticks'])
    original=read(parent/'contract.json');inputs=dict(original['input_sha256'])
    for path,h in inputs.items():guard();assert sha256(path)==h,path
    for name in ['contract.json','complete.json','terminal.json','independent-audit.json','visual-review.json']:
        path=parent/name;inputs[str(path)]=sha256(path)
    for d in [2,3]:
        record=read(parent/f'{d}d/complete.json')
        for name,h in record['files'].items():
            path=parent/f'{d}d'/name;assert sha256(path)==h;inputs[str(path)]=h
    source=Path(__file__).parent
    provenance=read(source/'parent-source-provenance.json')
    for name,h in provenance['files'].items():assert sha256(parent_code/name)==h
    for name in ['model.py','gpu.py','gpu_watch.py','safe_gpu_lease.py','totalcap.py']:
        assert sha256(source/name)==sha256(parent_code/name)
    for path in source.glob('*.py'):ast.parse(path.read_text())
    STUDY.mkdir()
    for path in parent.iterdir():
        if path.is_file() and (path.suffix=='.npy' or path.name.startswith('baseline-')):
            os.link(path,STUDY/path.name);inputs[str(STUDY/path.name)]=sha256(path)
    result=subprocess.run(['/home/enjalot/code/latent-basemap/.venv/bin/python','-c','import common,model,worker,watch'],cwd=source,
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stderr
    CODE.mkdir()
    for path in source.iterdir():
        if path.is_file() and path.suffix in ['.py','.json']:shutil.copy2(path,CODE/path.name)
    write_json(CODE/'manifest.json',{p.name:sha256(p) for p in sorted(CODE.iterdir())})
    plan={k:v for k,v in original.items() if k not in ['input_sha256','registered_utc','successful_updates_each_dimension','checkpoints','feasibility_screen','future10000_update_cost_forecast','additional_storage_plan_gib','qualification']}
    plan.update(registered_utc=now(),status='registered_fixed_10000_endpoint',parent=str(parent),
        successful_updates_each_dimension=10000,additional_updates_each_dimension=8000,checkpoints=[4000,6000,10000],
        qualification='Fresh process restores original2-step canary and matches original continuous4 state exactly; then restores actual2,000state. All canary updates discarded.',
        feasibility_screen='Only10,000endpoint can qualify: neuralMSE<=.95 of source-affineMSE on the fixed1,024 regression-heldout witnesses; report full100Kholdout error and train/holdout gap. No map admission follows automatically.',
        rationale='Two2Kpilots are61.5%/98.2% worse than affine,but heldouterror still declines and measuredfitcosts are4.82/3.67seconds. One fixed10Kendpoint tests remaining dose at low cost; no sweep or automatic extension.',
        additional_storage_plan_gib=0,covered_by_original_preflight2GiB=True,input_sha256=inputs)
    write_json(STUDY/'contract.json',plan);write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    write_json(STUDY/'preparation.json',{'status':'passed','completed_utc':now(),'parent_inputs_states_and_source_bound':True,
        'unchanged_model_optimizer_targets_and_split':True,'same_process_parent_audit_reused':True,
        'fresh_process_check_still_required':True,'CPU_imports_passed':True,'final_test_queries_used':False})
    print(read(STUDY/'execution.json'))

if __name__=='__main__':run()
