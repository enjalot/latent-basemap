"""Preserve the admission failure and freeze one remaining 12M milestone."""
import ast
import shutil
import subprocess
import torch
from size_dose_common import *

def run():
    started=time.monotonic();guard()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if STUDY.exists() or CODE.exists():raise FileExistsError('Preserve recovery preparation')
    old=read(ORIGINAL/'contract.json');failure=read(ORIGINAL/'terminal.json')
    assert failure['status']=='incomplete' and failure['all_started_children_exited']
    assert 'fit-3d-300000' in failure['error']
    assert 'GPU has another compute process despite free locks' in (ORIGINAL/'fit-3d-300000.log').read_text()
    assert not any((ORIGINAL/'fits/3d/segment-300000').iterdir())
    assert not (ORIGINAL/'fits/3d/u0300000').exists()
    assert not alive(read(ORIGINAL/'window.json')['controller'])
    inputs=dict(old['input_sha256'])
    for path in [ORIGINAL/n for n in ['contract.json','execution.json','decision.json','window.json','terminal.json',
        'progress.json','fit-3d-300000.log','admission-failure-review.json','cuda-qualification.json']]:inputs[str(path)]=sha256(path)
    completed=[]
    for d,dose in [(2,100000),(3,100000),(2,200000),(3,200000),(2,300000)]:
        folder=ORIGINAL/f'fits/{d}d/u{dose:07d}';receipt=read(folder/'complete.json')
        assert receipt['status']=='complete' and receipt['completed_total']==dose
        for name,h in receipt['files'].items():checked(folder/name,h);inputs[str(folder/name)]=h
        inputs[str(folder/'complete.json')]=sha256(folder/'complete.json')
        inputs[str(folder.parent/'contract.json')]=sha256(folder.parent/'contract.json')
        saved=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
        assert saved['binding']==read(folder.parent/'contract.json') and saved['completed_total']==dose
        assert sorted(set(float(v['step']) for v in saved['optimizer']['state'].values()))==[float(dose)]
        completed.append({'dimension':d,'updates':dose,'complete_sha256':sha256(folder/'complete.json'),'optimizer_steps_checked':True})
        del saved
    for d in [2,3]:
        for dose in [100000,200000]:
            folder=ORIGINAL/'control-maps'/key(2,d,dose)
            for name in ['coordinates.f32.npy','complete.json']:inputs[str(folder/name)]=sha256(folder/name)
    for path,h in inputs.items():guard();checked(path,h)
    names=['size_dose_common.py','size_dose_state.py','size_dose_gpu.py','qualify_size_dose_cuda.py',
        'train_size_dose.py','size_dose_contrasts.py','score_size_dose.py','render_size_dose.py',
        'run_size_dose.py','safe_gpu_lease.py','prepare_size_dose.py']
    for name in names:ast.parse(Path(__file__).with_name(name).read_text())
    for name in ['size_dose_state.py','size_dose_gpu.py','size_dose_contrasts.py','render_size_dose.py']:
        assert sha256(Path(__file__).with_name(name))==sha256(C/'matched-size-dose-code-v1'/name)
    CODE.mkdir();STUDY.mkdir()
    for name in names:shutil.copyfile(Path(__file__).with_name(name),CODE/name)
    write_json(CODE/'manifest.json',{n:sha256(CODE/n) for n in names})
    historical=100000/read(ORIGINAL/'cuda-qualification.json')['records'][1]['updates_per_second']*1.2+600
    plan=dict(old,status='prepared_recovery_before_remaining_milestone',created_utc=now(),
        input_sha256=inputs,dependencies={**old['dependencies'],str(C/'matched-size-dose-code-v1'):sha256(C/'matched-size-dose-code-v1/manifest.json')},
        fit_window_seconds=3600,program_window_seconds=5400,qualification_seconds=600,
        historical_remaining_forecast_seconds=historical,
        wait_for_actual_process_exit=old['wait_for_actual_process_exit']+[read(ORIGINAL/'window.json')['controller']],
        recovery={'original_contract_sha256':sha256(ORIGINAL/'contract.json'),'original_terminal_sha256':sha256(ORIGINAL/'terminal.json'),
            'remaining_training':'3D200Kto300K only; fullmodel/optimizer/scaler/privateandglobalRNGunchangedwhenrebindingprovenance',
            'preserved_endpoints':completed,'scoring':'Original14endpoints and90contrasts unchanged; fivecompleted12Mmilestones readfromoriginalstudy.',
            'admission':'WaitwithoutGPUclaim; retryonlyresourceadmissionrefusals underunchangedsharedlocks/coordination/devicechecks. Neverterminateexternalprocesses.',
            'storage':'Usesoriginal6GiBreservation; noadditionalreservation.'})
    science=['hypothesis','training_rows','dimensions','parent_total_updates','doses','recipe','parents','schedule',
        'rolling_checkpoint_every_successful_updates','partial_runs','projection','old_controls','source_query_panel',
        'metrics','family_size','bootstrap_resamples','bootstrap_seed','contrast_family','primary',
        'intermediate_and_within_size_contrasts','interpretation','prior_counterevidence','no_automatic_promotion_or_further_extension','final_test_queries_used']
    assert all(plan[k]==old[k] for k in science)
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    write_json(STUDY/'scientific-settings-diff.json',{'status':'passed','unchanged_fields':science,
        'byte_identical_helpers':['size_dose_state.py','size_dose_gpu.py','size_dose_contrasts.py','render_size_dose.py'],
        'changes':'Output/provenancerouting,exactparentmetadatarebinding,remainingsegmentonly,runtimewindowandstrictadmissionwaiting.','new_quality_scores_computed':False})
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH='/home/enjalot/code/latent-basemap')
    exe='/home/enjalot/code/latent-basemap/.venv/bin/python'
    result=subprocess.run([exe,'-c','import '+','.join(n[:-3] for n in names)],env=env,cwd=CODE,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    control_env=dict(env);control_env.pop('CUDA_VISIBLE_DEVICES')
    result=subprocess.run([exe,str(CODE/'run_size_dose.py')],env=control_env,capture_output=True,text=True,timeout=60)
    assert result.returncode!=0 and 'decision.json' in result.stderr
    assert not any((STUDY/n).exists() for n in ['fits','maps','window.json','terminal.json'])
    write_json(STUDY/'preparation.json',{'status':'passed_preparation_only','completed_utc':now(),
        'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json'),
        'scientific_settings_diff_sha256':sha256(STUDY/'scientific-settings-diff.json'),'five_completed_12M_states_bound':True,
        'failed_original_segment_empty_and_controller_exited':True,'imports_and_missing_decision_refusal_passed':True,
        'fresh_parent200K_GPU_replay_and_timing_required':True,'seconds':time.monotonic()-started,
        'new_quality_scores_computed':False,'final_test_queries_used':False})
    print(json.dumps(read(STUDY/'execution.json')))

if __name__=='__main__':run()
