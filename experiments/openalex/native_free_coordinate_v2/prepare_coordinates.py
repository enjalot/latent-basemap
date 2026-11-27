"""Rebind the unchanged free-coordinate experiment to the recovered predecessor."""
import ast
import shutil
import subprocess
from coordinate_common import *

def run():
    started=time.monotonic();guard()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if STUDY.exists() or CODE.exists():raise FileExistsError('Preserve successor preparation')
    oldroot=C/'native-free-coordinate-v1';oldcode=C/'native-free-coordinate-code-v1'
    old=read(oldroot/'contract.json');oldex=read(oldroot/'execution.json')
    checked(oldroot/'contract.json',oldex['contract_sha256']);checked(oldcode/'manifest.json',oldex['manifest_sha256'])
    assert read(oldroot/'launch-outcome.json')['status']=='stopped_before_window_due_to_predecessor_failure'
    assert not Path('/proc',str(read(oldroot/'launch.json')['controller_pid'])).exists()
    assert not any((oldroot/n).exists() for n in ['window.json','fits','maps'])
    assert read(PREDECESSOR/'preparation.json')['status']=='passed_preparation_only'
    assert read(PREDECESSOR/'scientific-settings-diff.json')['status']=='passed'
    inputs=dict(old['input_sha256'])
    for q in [oldroot/'contract.json',oldroot/'execution.json',oldroot/'preparation.json',oldroot/'cpu-qualification.json',
        oldroot/'launch-outcome.json',PREDECESSOR/'contract.json',PREDECESSOR/'preparation.json',
        PREDECESSOR/'scientific-settings-diff.json',PREDECESSOR/'admission-wrapper-qualification.json']:
        inputs[str(q)]=sha256(q)
    for q,h in inputs.items():guard();checked(q,h)
    unchanged=['coordinate_optimizer.py','qualify_coordinates.py','score_coordinates.py','render_coordinates.py','run_coordinates.py']
    for n in unchanged:assert sha256(Path(__file__).with_name(n))==sha256(oldcode/n)
    assert sha256(Path(__file__).with_name('safe_gpu_lease.py'))==read(PREDECESSOR/'admission-wrapper-qualification.json')['helper_sha256']
    names=unchanged+['coordinate_common.py','train_coordinates.py','safe_gpu_lease.py','prepare_coordinates.py']
    for n in names:ast.parse(Path(__file__).with_name(n).read_text())
    CODE.mkdir();STUDY.mkdir()
    for n in names:shutil.copyfile(Path(__file__).with_name(n),CODE/n)
    write_json(CODE/'manifest.json',{n:sha256(CODE/n) for n in names})
    plan=dict(old,prepared_utc=now(),input_sha256=inputs,
        dependencies={**old['dependencies'],str(oldcode):sha256(oldcode/'manifest.json')},
        execution_successor={'original_contract_sha256':sha256(oldroot/'contract.json'),
            'original_launch_outcome_sha256':sha256(oldroot/'launch-outcome.json'),
            'predecessor_contract_sha256':sha256(PREDECESSOR/'contract.json'),
            'changes':'Study/codeoutputroots,completedpredecessorrouteandstrictGPUadmissionwaiting;scientificsettingsunchanged.',
            'additional_storage_reservation_gib':0,'shares_original3GiB_reservation':True})
    science=list(read(INTENT))
    assert all(plan[k]==old[k] for k in science)
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    write_json(STUDY/'scientific-settings-diff.json',{'status':'passed','unchanged_scientific_fields':science,
        'byte_identical_workers':unchanged,'only_runtime_changes':plan['execution_successor']['changes'],
        'new_quality_scores_computed':False})
    source=read(oldroot/'cpu-qualification.json');assert source['status']=='passed'
    checked(oldcode/'qualify_coordinates.py',source['worker_sha256'])
    qual=dict(source,contract_sha256=sha256(STUDY/'contract.json'),
        provenance={'source_receipt':str(oldroot/'cpu-qualification.json'),'source_receipt_sha256':sha256(oldroot/'cpu-qualification.json'),
            'unchanged_math_and_qualification_worker_reused':True,'fresh_actual2M_GPU_checks_still_required':True})
    write_json(STUDY/'cpu-qualification.json',qual)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH='/home/enjalot/code/latent-basemap')
    exe='/home/enjalot/code/latent-basemap/.venv/bin/python'
    result=subprocess.run([exe,'-c','import '+','.join(n[:-3] for n in names)],cwd=CODE,env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    result=subprocess.run([exe,str(CODE/'run_coordinates.py')],env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode!=0 and 'decision.json' in result.stderr
    assert not any((STUDY/n).exists() for n in ['fits','maps','window.json','terminal.json'])
    write_json(STUDY/'preparation.json',{'status':'passed_preparation_only','completed_utc':now(),
        'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json'),
        'cpu_qualification_sha256':sha256(STUDY/'cpu-qualification.json'),'scientific_settings_diff_sha256':sha256(STUDY/'scientific-settings-diff.json'),
        'inputs_rechecked_and_original_execution_preserved':True,'imports_and_missing_decision_refusal_passed':True,
        'qualified_numerical_workers_byte_identical':True,'seconds':time.monotonic()-started,
        'GPU_qualification_required_before_production':True,'new_quality_scores_computed':False,'final_test_queries_used':False})
    print(json.dumps(read(STUDY/'execution.json')))

if __name__=='__main__':run()
