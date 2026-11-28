"""Freeze the extension using existing conditional affinities and selected full states."""
import ast
import subprocess
from partial_core import *


def run():
    guard();assert not STUDY.exists() and not CODE.exists()
    assert sha(INTENT)=='ebfdc8de47a5be0e2297cc49133b519d2c9953eceb64c3793f936961b0761ec8'
    intent=read(INTENT);prior=read(PARENT/'contract.json')
    assert read(PARENT/'post-completion-review-v1.json')['status']=='passed'
    assert intent['cases']==[list(v) for v in CASES] and intent['family_size']==54
    inputs={**prior['input_sha256'],**intent['input_sha256'],str(INTENT):sha(INTENT)}
    for fn,h in read(PARENT/'affinities/complete.json')['files'].items():inputs[str(PARENT/'affinities'/fn)]=h
    inputs[str(PARENT/'affinities/complete.json')]=sha(PARENT/'affinities/complete.json')
    for d in [2,3]:
        for panel in ['original250k','density2m']:
            folder=score_paths(d)['priorPartial']/panel
            for fn in ['score.json','recall.f64.npy','continuity.f64.npy']:inputs[str(folder/fn)]=sha(folder/fn)
        inputs[str(score_paths(d)['priorPartial']/'complete.json')]=sha(score_paths(d)['priorPartial']/'complete.json')
    for p,h in inputs.items():guard();assert sha(p)==h,p
    dependencies={**prior['dependencies'],str(PARENT_CODE):sha(PARENT_CODE/'manifest.json'),str(C/'partial-dose-extension-code-v1'):sha(C/'partial-dose-extension-code-v1/manifest.json')}
    for folder,h in dependencies.items():
        folder=Path(folder);assert sha(folder/'manifest.json')==h
        for fn,value in read(folder/'manifest.json').items():assert sha(folder/fn)==value
    source=Path(__file__).parent
    old_tree=ast.parse((PARENT_CODE/'partial_core.py').read_text())
    new_tree=ast.parse((source/'partial_core.py').read_text())
    unchanged=['fixed_reference','frame','new_partial','optimize','save_state','restore','same','scalar_force_fixture']
    for fn in unchanged:
        a=next(n for n in old_tree.body if isinstance(n,ast.FunctionDef) and n.name==fn)
        b=next(n for n in new_tree.body if isinstance(n,ast.FunctionDef) and n.name==fn)
        assert ast.dump(a)==ast.dump(b),fn
    for p in source.glob('*.py'):ast.parse(p.read_text())
    smoke=subprocess.run([str(C/'tsne-env/bin/python'),'-c',
        'import partial_core,qualify,run,analysis; assert len(partial_core.CASES)==2; assert partial_core.STARTS=={2:100,3:10}; assert partial_core.CODE.name=="partial-midpoint-code-v1"'],
        cwd=source,capture_output=True,text=True,timeout=60,
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='2'))
    assert smoke.returncode==0,smoke.stderr
    CODE.mkdir();STUDY.mkdir()
    for p in source.glob('*.py'):shutil.copy2(p,CODE/p.name)
    write(CODE/'manifest.json',{p.name:sha(p) for p in sorted(CODE.glob('*.py'))})
    write(STUDY/'contract.json',{'status':'registered_before_new_qualification','utc':now(),
        'intent_sha256':sha(INTENT),'scientific_intent':intent,'cases':CASES,'input_sha256':inputs,
        'dependencies':dependencies,'versions':prior['versions'],'roles':prior['roles'],
        'storage':'1GiB shared qualification+production;3D restart proof and affinity arrays reused by hash without copying.',
        'unchanged_numerical_functions_AST_checked':unchanged,'source_import_smoke_passed':True,
        'family_size':54,'bootstrap_draws':100000,'bootstrap_seed':2026101845,
        'final_test_queries_used':False,'GPU_used':False})
    write(STUDY/'execution.json',{'contract_sha256':sha(STUDY/'contract.json'),'manifest_sha256':sha(CODE/'manifest.json')})
    print(json.dumps(read(STUDY/'execution.json')))


if __name__=='__main__':run()
