"""Bind all inputs and freeze the prospective qualification and production code."""
import ast
from partial_core import *

def run():
    guard(); assert not STUDY.exists() and not CODE.exists()
    intent=read(INTENT)
    assert sha(INTENT)=='005b4a4948c14820ac5778aef3ea35efec232e25102b2c9a2cbbfe451fa9aac1'
    inputs=dict(intent['input_sha256']);inputs[str(INTENT)]=sha(INTENT)
    search=read(SEARCH/'complete.json')
    assert search['evaluation_rows']==2005000 and not search['final_test_queries_used']
    inputs.update({str(SEARCH/n):v for n,v in search['files'].items()})
    for d in [2,3]:
        p=paths(d); fit=read(p['reference'].parent/'complete.json')
        mapped=read(p['support4M'].parent/'complete.json'); proj=read(p['projection'])
        assert fit['status']==mapped['status']==proj['status']=='complete'
        assert not any(r.get('final_test_queries_used') for r in [fit,mapped,proj])
        inputs[str(p['reference'])]=fit['coordinate_sha256']
        inputs[str(p['support4M'])]=mapped['coordinate_sha256']
        inputs[str(p['native'])]=proj['native_sha256']
        inputs[str(p['initial'])]=proj['initialization_sha256']
        for q in [p['projection'],p['reference'].parent/'complete.json',p['support4M'].parent/'complete.json']:
            inputs[str(q)]=sha(q)
        for name,folder in score_paths(d).items():
            control=p[name]
            for panel in ['original250k','density2m']:
                record=read(folder/panel/'score.json')
                inputs[str(control)]=record['binding']['coordinate_sha256']
                for n in ['score.json','recall.f64.npy','continuity.f64.npy']:
                    inputs[str(folder/panel/n)]=sha(folder/panel/n)
    extra=[C/'density-2m-v1'/n for n in ['contract.json','reference_store_rows.u32.npy',
        'query_store_rows.u32.npy','query_source_rows.u32.npy']]
    extra += [C/'support4m-graph-v1/anchor_store_rows.u32.npy',ROOT/'validation/query-metadata.json']
    for folder in [ROOT/'validation/source-truth',C/'density-2m-v1/source-truth']:
        extra += [folder/'complete.json']+list(folder.glob('*.npy'))
    for p in extra: inputs[str(p)]=sha(p)
    for p,value in inputs.items():
        guard();assert sha(p)==value,p
    refs=np.load(C/'density-2m-v1/reference_store_rows.u32.npy')
    queries=np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    anchors=np.load(C/'support4m-graph-v1/anchor_store_rows.u32.npy')
    assert refs.shape==(2000000,) and anchors.shape==(4000000,)
    assert len(np.unique(refs))==len(refs) and len(np.unique(anchors))==len(anchors)
    np.testing.assert_array_equal(queries,np.arange(250000,255000))
    np.testing.assert_array_equal(refs[:250000],np.arange(250000))
    assert not np.any((refs>=250000)&(refs<260000))
    assert not np.intersect1d(anchors,np.concatenate([refs,queries,np.arange(255000,260000)])).size
    dependencies={}
    for folder in DEPS:
        for n,v in read(folder/'manifest.json').items():assert sha(folder/n)==v
        dependencies[str(folder)]=sha(folder/'manifest.json')
    import openTSNE,scipy
    package=Path(openTSNE.__file__).parent
    # Bind installed numerical implementation, including its compiled extensions.
    for pattern in ['*.py','*.so']:
        for p in package.glob(pattern):inputs[str(p)]=sha(p)
    source=Path(__file__).parent
    for p in source.glob('*.py'):ast.parse(p.read_text())
    CODE.mkdir();STUDY.mkdir()
    for p in source.glob('*.py'):shutil.copy2(p,CODE/p.name)
    write(CODE/'manifest.json',{p.name:sha(p) for p in sorted(CODE.glob('*.py'))})
    write(STUDY/'contract.json',{'status':'registered_before_qualification','utc':now(),
        'intent_sha256':sha(INTENT),'scientific_intent':intent,'cases':CASES,'input_sha256':inputs,
        'dependencies':dependencies,'versions':{'openTSNE':openTSNE.__version__,'numpy':np.__version__,'scipy':scipy.__version__},
        'roles':{'training_anchors_disjoint_from_all_evaluation_and_final_rows':True,
                 'same_2M_reference_then_5K_development_order':True},
        'storage':'Shared4GiB intent allocation across qualification and production; no double charge',
        'final_test_queries_used':False,'GPU_used':False})
    write(STUDY/'execution.json',{'contract_sha256':sha(STUDY/'contract.json'),
                                'manifest_sha256':sha(CODE/'manifest.json')})
    print(json.dumps(read(STUDY/'execution.json')),flush=True)

if __name__=='__main__':run()
