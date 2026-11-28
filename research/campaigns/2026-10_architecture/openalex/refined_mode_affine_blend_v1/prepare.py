"""Freeze implementation of the already registered six-candidate intent."""
import ast
from blend_common import *


def run():
    guard();assert not STUDY.exists() and not CODE.exists()
    intent=read(INTENT)
    assert sha256(INTENT)=='25fcce5dfaaed4ff4072b36b428d6c2faacd87350d0a823e09ca691cc3f4be8f'
    inputs=dict(intent['input_sha256']);inputs[str(INTENT)]=sha256(INTENT)
    for p,digest in inputs.items():
        guard();assert sha256(p)==digest,p
    for name in ['support4m-refinement-v2','refined-mode-v1']:
        parent=C/name
        assert read(parent/'summary.json')['status']=='complete'
        audit=read(parent/'result-audit.json')
        assert audit['status']=='passed' and audit['summary_sha256']==sha256(parent/'summary.json')
    roles=role_check();math=fixtures();bounds={}
    extras=[C/'density-2m-v1'/n for n in ['contract.json','reference_store_rows.u32.npy',
        'query_store_rows.u32.npy','query_source_rows.u32.npy']]+[ROOT/'validation/query-metadata.json']
    for truth in [ROOT/'validation/source-truth',C/'density-2m-v1/source-truth']:
        extras += [truth/'complete.json']+list(truth.glob('*.npy'))
    for d in [2,3]:
        maps={name:np.load(p,mmap_mode='r') for name,p in paths(d).items()}
        for name,array in maps.items():
            assert array.shape==(2005000,d) and array.dtype==np.float32 and np.isfinite(array).all()
            maximum=float(np.linalg.norm(array.astype(np.float64)-maps['direct300K'],axis=1).max())
            assert maximum<=5
            bounds[f'{d}d-{name}']=maximum
            if name!='direct300K':
                p=paths(d)[name];receipt=read(p.parent/'complete.json')
                assert receipt['status']=='complete' and not receipt['final_test_queries_used']
                assert receipt['coordinate_sha256']==sha256(p)
                parent='support4m-refinement-v2' if name=='support4M' else 'refined-mode-v1'
                assert receipt['contract_sha256']==sha256(C/parent/'contract.json')
                extras.append(p.parent/'complete.json')
        for folder in score_paths(d).values():
            for panel in BUDGETS:
                extras += [folder/panel/n for n in ['score.json','recall.f64.npy','continuity.f64.npy']]
    for p in extras:
        guard();inputs[str(p)]=sha256(p)
    dependencies={}
    for folder in DEPENDENCIES:
        for name,value in read(folder/'manifest.json').items():
            assert sha256(folder/name)==value
        dependencies[str(folder)]=sha256(folder/'manifest.json')
    for p in Path(__file__).parent.glob('*.py'):
        ast.parse(p.read_text())
    CODE.mkdir();STUDY.mkdir()
    for p in Path(__file__).parent.glob('*.py'):
        shutil.copy2(p,CODE/p.name)
    write_json(CODE/'manifest.json',{p.name:sha256(p) for p in sorted(CODE.glob('*.py'))})
    write_json(STUDY/'contract.json',{'status':'registered_before_new_blend_quality','utc':now(),
        'intent_sha256':sha256(INTENT),'scientific_intent':intent,'cases':CASES,
        'dependencies':dependencies,'input_sha256':inputs,
        'storage_accounting':'Existing0.5GiB intent allocation; do not charge a second time.',
        'final_test_queries_used':False,'GPU_used':False})
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),
        'manifest_sha256':sha256(CODE/'manifest.json')})
    write_json(STUDY/'preparation.json',{'status':'passed','utc':now(),'roles':roles,
        'math_fixtures':math,'all_parent_row_maximum_displacements':bounds,
        'new_quality_evaluated':False,'final_test_queries_used':False})
    print(json.dumps(read(STUDY/'execution.json')),flush=True)


if __name__=='__main__':
    run()
