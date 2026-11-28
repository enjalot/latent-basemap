"""Freeze a pathname-only scoring correction with separate output storage."""
import ast
import shutil
import subprocess
from refinement_3d_score_common import *


def run():
    started=time.monotonic();source.qualify()
    if STUDY.exists() or CODE.exists():
        raise FileExistsError('Preserve scoring recovery')
    assert read(SOURCE/'terminal.json')['status']=='incomplete'
    assert read(SOURCE/'terminal.json')['all_started_children_exited']
    assert read(SOURCE/'fit/terminal.json')['status']=='complete'
    assert not alive(read(SOURCE/'window.json')['controller'])
    assert not any((SOURCE/n).exists() for n in ['maps','scores','summary.json'])
    assert 'FileNotFoundError' in (SOURCE/'score-and-audit.log').read_text()
    assert 'fit_refinement.py' in (SOURCE/'score-and-audit.log').read_text()
    # Only source/output routing and the missing filename may differ. The
    # comparison, scalar, bootstrap and decision code remains identical.
    expected=(SOURCECODE/'score_refinement_3d.py').read_text()
    expected=expected.replace('from refinement_3d_common import *','from refinement_3d_score_common import *')
    expected=expected.replace("STUDY/f'fit/","SOURCE/f'fit/").replace("STUDY/'fit/","SOURCE/'fit/")
    expected=expected.replace("STUDY/'full-restart-qualification.json'","SOURCE/'full-restart-qualification.json'")
    expected=expected.replace("STUDY/'initialization.f64.npy'","SOURCE/'initialization.f64.npy'")
    expected=expected.replace("checked(STUDY/'contract.json', binding['contract_sha256']); checked(STUDY/'window.json', binding['window_sha256'])",
        "checked(SOURCE/'contract.json', binding['contract_sha256']); checked(SOURCE/'window.json', binding['window_sha256'])")
    expected=expected.replace("checked(CODE/'fit_refinement.py', binding['worker_sha256'])",
        "checked(SOURCECODE/'fit_refinement_3d.py', binding['worker_sha256'])")
    assert Path(__file__).with_name('score_refinement_3d.py').read_text()==expected
    binding=read(SOURCE/'fit/contract.json')
    checked(SOURCECODE/'fit_refinement_3d.py',binding['worker_sha256'])
    paths=[SOURCE/'terminal.json',SOURCE/'fit/terminal.json',SOURCE/'score-and-audit.log',
        SOURCE/'fit/contract.json',SOURCE/'initialization.f64.npy',SOURCE/'full-restart-qualification.json']
    for iteration in MILESTONES:
        folder=SOURCE/f'fit/i{iteration:05d}';receipt=read(folder/'complete.json')
        assert receipt['completed_updates']==iteration and receipt['binding']==binding
        checked(folder/'anchors.f64.npy',receipt['coordinate_sha256'])
        checked(folder/'state.pkl',receipt['checkpoint_sha256'])
        paths.extend(folder/name for name in ['complete.json','anchors.f64.npy','state.pkl'])
    names=['refinement_3d_score_common.py','prepare_refinement_3d_score.py',
        'score_refinement_3d.py','render_refinement_3d.py','run_refinement_3d_score.py']
    for n in names:ast.parse(Path(__file__).with_name(n).read_text())
    CODE.mkdir();STUDY.mkdir()
    for n in names:shutil.copyfile(Path(__file__).with_name(n),CODE/n)
    write_json(CODE/'manifest.json',{n:sha256(CODE/n) for n in names})
    write_json(STUDY/'contract.json',{'created_utc':now(),'status':'prepared_before_recovery_scoring',
        'scientific_contract':str(SOURCE/'contract.json'),'scientific_contract_sha256':sha256(SOURCE/'contract.json'),
        'family_size':135,'scientific_settings_unchanged':True,
        'correction':'Validate the actual frozen fit_refinement_3d.py filename instead of nonexistent fit_refinement.py. Read unchanged v2 states; route new maps/scores/audits to this separate successor.',
        'input_sha256':{str(p):sha256(p) for p in paths},'program_window_seconds':900,
        'CPU_threads':4,'RSS_limit_gib':8,'storage':'Within the unused scoring allocation of the existing3GiB v2 reservation.',
        'additional_storage_plan_gib':0,'GPU_used':False,'new_fit_updates':0,'final_test_queries_used':False})
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),
        'manifest_sha256':sha256(CODE/'manifest.json')})
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    executable='/home/enjalot/code/latent-basemap/.venv/bin/python'
    result=subprocess.run([executable,'-c','import score_refinement_3d,render_refinement_3d,run_refinement_3d_score'],
        cwd=CODE,env=env,text=True,capture_output=True,timeout=60)
    assert result.returncode==0,result.stderr
    result=subprocess.run([executable,str(CODE/'run_refinement_3d_score.py')],env=env,text=True,capture_output=True,timeout=60)
    assert result.returncode!=0 and 'decision.json' in result.stderr
    assert not any((STUDY/n).exists() for n in ['maps','window.json','terminal.json'])
    write_json(STUDY/'preparation.json',{'status':'passed','completed_utc':now(),'contract_sha256':sha256(STUDY/'contract.json'),
        'scoring_changes_exactly_equal_declared_routing_and_filename_patch':True,
        'source_fit_states_rehashed':True,'source_scoring_output_absent':True,
        'imports_and_missing_decision_refusal_passed':True,'seconds':time.monotonic()-started,'final_test_queries_used':False})
    print(json.dumps({'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')}))


if __name__=='__main__':
    run()
