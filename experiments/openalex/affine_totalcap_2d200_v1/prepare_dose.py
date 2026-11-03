"""Freeze the single existing snapshot, controls, math and inference family."""
import ast
import pickle
import shutil
import subprocess
from dose_common import *

def run():
    started=time.monotonic();guard()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if STUDY.exists() or CODE.exists():raise FileExistsError('Preserve transfer attempt')
    intent=read(INTENT)
    assert intent['dimension']==2 and intent['normal_updates']==200 and intent['family_size']==27
    assert intent['bootstrap_seed']==2026101791 and not intent['new_coordinate_training']
    for p,h in intent['evidence_sha256'].items():checked(p,h)
    p=paths(2);snapshot=p['snapshot']
    for parent in [PRIOR,p['leader']]:
        assert read(parent/'result-audit.json')['status']=='passed'
        assert read(parent/'terminal.json')['all_children_exited']
        assert not alive(read(parent/'window.json')['controller'])
    allpaths=[INTENT,*map(Path,intent['evidence_sha256']),p['direct'],p['direct'].parent/'complete.json',
        p['native'],C/'training-generalization-v1/native-2d-complete.json',
        C/'training-generalization-v1/identity-audit.json',p['incumbent_map'],p['incumbent_map'].parent/'complete.json',
        PRIOR/'contract.json',PRIOR/'fit/contract.json',PRIOR/'fit/terminal.json',PRIOR/'initialization.f64.npy',
        PRIOR/'full-restart-qualification.json',ROOT/'validation/query-metadata.json',ROOT/'qualified-selection/complete.json',
        C/'density-2m-v1/contract.json',ROOT/'training/uniform-2000000/graph/store_rows.u32.npy',
        C/'large-tsne-2m-v1/anchor_store_rows.u32.npy',SEARCH/'complete.json',SEARCH/'nearest.u32.npy',SEARCH/'cosine.f32.npy',
        C/'affine-bounded-v1/math-qualification.json',C/'affine-totalcap-3d200-v1/math-qualification.json',
        C/'refinement-dose-v1/preparation-checks/complete.json',C/'refinement-dose-v1/contract.json',
        C/'refinement-dose-v2/scientific-settings-diff.json']
    allpaths += [C/'density-2m-v1'/n for n in ['reference_store_rows.u32.npy','query_store_rows.u32.npy','query_source_rows.u32.npy']]
    for folder in [ROOT/'validation/source-truth',C/'density-2m-v1/source-truth']:
        allpaths += [folder/n for n in ['complete.json','offsets.u64.npy','reference_indices.u32.npy','mass.f64.npy']]
    for folder in [C/'native-local-cap-v1/control-2d',p['incumbent_scores']]:
        for panel in ['original250k','density2m']:
            allpaths += [folder/panel/n for n in ['score.json','recall.f64.npy','continuity.f64.npy']]
    inputs={}
    for path in dict.fromkeys(allpaths):guard();inputs[str(path)]=sha256(path)
    checked(p['direct'],read(p['direct'].parent/'complete.json')['coordinate_sha256'])
    checked(p['native'],read(C/'training-generalization-v1/native-2d-complete.json')['files'][p['native'].name])
    checked(p['incumbent_map'],read(p['incumbent_map'].parent/'complete.json')['coordinate_sha256'])
    receipt=read(snapshot/'complete.json');binding=read(PRIOR/'fit/contract.json')
    assert receipt['completed_updates']==200 and receipt['binding']==binding
    assert binding['contract_sha256']==sha256(PRIOR/'contract.json')
    checked(snapshot/'state.pkl',receipt['checkpoint_sha256']);checked(snapshot/'anchors.f64.npy',receipt['coordinate_sha256'])
    with (snapshot/'state.pkl').open('rb') as f:state=pickle.load(f)
    assert state['binding']==binding and state['completed_updates']==200
    np.testing.assert_array_equal(state['coordinates'],np.load(snapshot/'anchors.f64.npy'))
    for a in [state['coordinates'],*state['optimizer'].values()]:
        assert a.shape==(2000000,2) and a.dtype==np.float64 and np.isfinite(a).all()
    del state
    ids=np.load(C/'large-tsne-2m-v1/anchor_store_rows.u32.npy')
    np.testing.assert_array_equal(ids,np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy'))
    refs=np.load(C/'density-2m-v1/reference_store_rows.u32.npy');queries=np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    assert len(ids)==2000000 and ids.min()>=260000 and not np.intersect1d(ids,np.r_[refs,queries]).size
    np.testing.assert_array_equal(queries,np.arange(250000,255000));assert not np.any((refs>=255000)&(refs<260000))
    assert read(C/'affine-bounded-v1/math-qualification.json')['status']=='passed'
    assert read(C/'affine-totalcap-3d200-v1/math-qualification.json')['status']=='passed'
    checks=read(C/'refinement-dose-v1/preparation-checks/complete.json')
    check=next(x for x in checks['map_replays'] if x['dimension']==2)
    assert check['all2005000_incumbent_positions_bit_identical'] and check['all2005000_zero_motion_positions_bit_identical']
    assert check['scalar_max_error']==0
    old=read(C/'refinement-dose-v1/contract.json')
    for path in [p['direct'],p['native'],p['incumbent_map'],SEARCH/'nearest.u32.npy',SEARCH/'cosine.f32.npy']:
        assert old['input_sha256'][str(path)]==inputs[str(path)]
    fixture=np.arange(4*5*9).reshape(4,5,9)
    matrix=np.column_stack([-np.eye(3,dtype=np.int64),np.ones(3,dtype=np.int64)])
    np.testing.assert_array_equal(np.concatenate([fixture[3]-fixture[k] for k in range(3)],axis=1),
        np.einsum('ck,kqm->qcm',matrix,fixture).reshape(5,27))
    names=['dose_common.py','prepare_dose.py','score_dose.py','render_dose.py','run_dose.py']
    for n in names:ast.parse(Path(__file__).with_name(n).read_text())
    CODE.mkdir();STUDY.mkdir()
    for n in names:shutil.copyfile(Path(__file__).with_name(n),CODE/n)
    write_json(CODE/'manifest.json',{n:sha256(CODE/n) for n in names})
    plan=dict(intent,prepared_utc=now(),intent_sha256=sha256(INTENT),metrics=METRICS,input_sha256=inputs,
        affinity_fingerprints=binding['affinity_fingerprints'],
        dependencies={str(q):sha256(q/'manifest.json') for q in DEPENDENCIES+
            [C/'affine-bounded-code-v1',C/'native-refinement-transport-code-v1',C/'refinement-dose-code-v1']},
        inherited_qualification='Pinned unchanged affine/totalcap math; all2.005M incumbent and zero-motion replay from completed preparation. Candidate gets fresh all-row bounds and scalar/metric/bootstrap audit.')
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    exe='/home/enjalot/code/latent-basemap/.venv/bin/python'
    result=subprocess.run([exe,'-c','import '+','.join(n[:-3] for n in names)],cwd=CODE,env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    result=subprocess.run([exe,str(CODE/'run_dose.py')],env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode!=0 and 'decision.json' in result.stderr
    assert not any((STUDY/n).exists() for n in ['maps','window.json','terminal.json'])
    write_json(STUDY/'preparation.json',{'status':'passed_preparation_only','completed_utc':now(),
        'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json'),
        'input_bytes_and_disjoint_roles_rechecked':True,'snapshot_coordinates_optimizer_binding_passed':True,
        'unchanged_math_and_allrow_incumbent_identity_qualification_reused':True,
        'imports_and_missing_decision_refusal_passed':True,'all27_contrast_signs_checked':True,
        'seconds':time.monotonic()-started,'new_quality_scores_computed':False,'final_test_queries_used':False})
    print(json.dumps(read(STUDY/'execution.json')))

if __name__=='__main__':run()
