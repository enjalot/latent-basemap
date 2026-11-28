"""Bind the3D implementation to the scientific intent registered before scores."""
import ast
import shutil
import subprocess
from affine_transfer_common import *


def run():
    started=time.monotonic();guard(rss_gib=4)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if STUDY.exists() or CODE.exists():
        raise FileExistsError('Preserve3D affine attempt')
    intent=read(INTENT)
    assert intent['dimension']==3 and intent['normal_updates']==200 and intent['ridge']==.1
    assert intent['linear_cap_factor']==2 and intent['family_size']==36
    assert intent['bootstrap_seed']==2026101775 and intent['bootstrap_resamples']==100000
    for path,digest in intent['input_sha256'].items():
        guard(rss_gib=4);checked(path,digest)
    for folder in [TWO_D,SCORES,PREVIOUS]:
        assert read(folder/'result-audit.json')['status']=='passed'
        assert read(folder/'terminal.json')['all_children_exited']
        assert not alive(read(folder/'window.json')['controller'])
    assert read(PRIOR/'fit/terminal.json')['status']=='complete'
    paths=[PREVIOUS/'summary.json',PREVIOUS/'result-audit.json',PREVIOUS/'terminal.json',
        PREVIOUS/'figures-v1/visual-review.json',PREVIOUS/'maps/ridge010-cap2/coordinates.f32.npy',
        PREVIOUS/'maps/ridge010-cap2/complete.json',INTENT,NATIVE,DIRECT,TRANSLATION,TRANSLATION.parent/'complete.json',
        BEST/'coordinates.f32.npy',BEST/'complete.json',SCORES/'summary.json',SCORES/'result-audit.json',
        SCORES/'terminal.json',SCORES/'contract.json',SCORES/'figures-v1/visual-review.json',
        SNAPSHOT/'anchors.f64.npy',SNAPSHOT/'state.pkl',SNAPSHOT/'complete.json',
        PRIOR/'initialization.f64.npy',PRIOR/'contract.json',PRIOR/'fit/contract.json',
        PRIOR/'fit/terminal.json',PRIOR/'full-restart-qualification.json',
        TWO_D/'summary.json',TWO_D/'result-audit.json',TWO_D/'terminal.json',
        DIRECT.parent/'complete.json',C/'training-generalization-v1/native-3d-complete.json',
        C/'training-generalization-v1/identity-audit.json',C/'density-2m-v1/contract.json',
        ROOT/'validation/query-metadata.json',ROOT/'qualified-selection/complete.json',
        ROOT/'training/uniform-2000000/graph/store_rows.u32.npy',
        C/'large-tsne-2m-v1/anchor_store_rows.u32.npy',SEARCH/'complete.json',
        SEARCH/'nearest.u32.npy',SEARCH/'cosine.f32.npy']
    paths += [C/'density-2m-v1'/n for n in ['reference_store_rows.u32.npy','query_store_rows.u32.npy','query_source_rows.u32.npy']]
    for folder in [ROOT/'validation/source-truth',C/'density-2m-v1/source-truth']:
        paths += [folder/n for n in ['complete.json','offsets.u64.npy','reference_indices.u32.npy','mass.f64.npy']]
    for panel in ['original250k','density2m']:
        for folder in [C/'native-local-cap-v1/control-3d'/panel,SCORES/'scores/i00200-uncapped'/panel,BEST/panel,PREVIOUS/'scores/ridge010-cap2'/panel]:
            paths += [folder/n for n in ['score.json','recall.f64.npy','continuity.f64.npy']]
    inputs={}
    for path in paths:
        guard(rss_gib=4);inputs[str(path)]=sha256(path)
    checked(NATIVE,read(C/'training-generalization-v1/native-3d-complete.json')['files'][NATIVE.name])
    checked(DIRECT,read(DIRECT.parent/'complete.json')['coordinate_sha256'])
    checked(TRANSLATION,read(TRANSLATION.parent/'complete.json')['coordinate_sha256'])
    checked(BEST/'coordinates.f32.npy',read(BEST/'complete.json')['binding']['coordinate_sha256'])
    checked(PREVIOUS/'maps/ridge010-cap2/coordinates.f32.npy',
        read(PREVIOUS/'maps/ridge010-cap2/complete.json')['coordinate_sha256'])
    receipt=read(SNAPSHOT/'complete.json')
    assert receipt['completed_updates']==200 and receipt['binding']==read(PRIOR/'fit/contract.json')
    checked(SNAPSHOT/'state.pkl',receipt['checkpoint_sha256'])
    checked(SNAPSHOT/'anchors.f64.npy',receipt['coordinate_sha256'])
    ids=np.load(C/'large-tsne-2m-v1/anchor_store_rows.u32.npy')
    np.testing.assert_array_equal(ids,np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy'))
    assert len(ids)==2000000 and ids.min()>=260000
    refs=np.load(C/'density-2m-v1/reference_store_rows.u32.npy');queries=np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    assert not np.intersect1d(ids,np.concatenate([refs,queries])).size
    np.testing.assert_array_equal(queries,np.arange(250000,255000))
    assert not np.any((refs>=255000)&(refs<260000))
    fixture=np.arange(5*3*9).reshape(5,3,9)
    delta=np.concatenate([fixture[4]-fixture[k] for k in range(4)],axis=1)
    matrix=np.array([[-1,0,0,0,1],[0,-1,0,0,1],[0,0,-1,0,1],[0,0,0,-1,1]])
    np.testing.assert_array_equal(delta,np.einsum('ck,kqm->qcm',matrix,fixture).reshape(3,36))
    names=['affine_displacement.py','affine_transfer_common.py','qualify_affine_transfer.py',
        'score_affine_transfer.py','render_affine_transfer.py','run_affine_transfer.py','prepare_affine_transfer.py']
    for n in names:ast.parse(Path(__file__).with_name(n).read_text())
    CODE.mkdir();STUDY.mkdir()
    for n in names:shutil.copyfile(Path(__file__).with_name(n),CODE/n)
    write_json(CODE/'manifest.json',{n:sha256(CODE/n) for n in names})
    plan=dict(intent,status='prepared_before3D_affine_qualification_or_scoring',prepared_utc=now(),
        intent_sha256=sha256(INTENT),ridges=RIDGES,metrics=METRICS,snapshot_normal_updates=200,
        input_sha256={**intent['input_sha256'],**inputs},
        dependencies={str(p):sha256(p/'manifest.json') for p in DEPENDENCIES+
            [C/'affine-bounded-3d-code-v1',C/'affine-bounded-code-v1',C/'native-refinement-3d-code-v2',C/'native-refinement-3d-score-code-v3']},
        wait_for_actual_exit=[read(SCORES/'window.json')['controller'],read(TWO_D/'window.json')['controller'],read(PREVIOUS/'window.json')['controller']],
        qualification='Independent3D augmented-design least squares; translation/rotation/scale/neighbor/frame invariance; zero-motion identity on all2.005Mrows; known affine and far-query cap fixture; degenerate/collinear support.',
        interpretation='One later3D snapshot chosen after audited50-step affine and200-step translation results; all other settings fixed. Reused development queries; not independent confirmation or paper replication.')
    for key in ['dimension','normal_updates','ridge','linear_cap_factor','controls','family_size','bootstrap_resamples','bootstrap_seed','screen']:
        assert plan[key]==intent[key]
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    executable='/home/enjalot/code/latent-basemap/.venv/bin/python'
    result=subprocess.run([executable,'-c','import '+','.join(n[:-3] for n in names)],cwd=CODE,env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    result=subprocess.run([executable,str(CODE/'qualify_affine_transfer.py')],env=env,capture_output=True,text=True,timeout=240)
    (STUDY/'qualification.log').write_text(result.stdout+result.stderr)
    assert result.returncode==0,result.stderr
    assert read(STUDY/'math-qualification.json')['status']=='passed'
    result=subprocess.run([executable,str(CODE/'run_affine_transfer.py')],env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode!=0 and 'decision.json' in result.stderr
    assert not any((STUDY/n).exists() for n in ['maps','window.json','terminal.json'])
    write_json(STUDY/'preparation.json',{'status':'passed_preparation_only','completed_utc':now(),
        'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json'),
        'intent_sha256':sha256(INTENT),'prospective_scientific_fields_unchanged':True,
        'input_bytes_and_disjoint_roles_rechecked':True,'all36_contrast_signs_checked':True,
        'math_qualification_sha256':sha256(STUDY/'math-qualification.json'),
        'imports_and_missing_decision_refusal_passed':True,'seconds':time.monotonic()-started,
        'new_quality_scores_computed':False,'final_test_queries_used':False})
    print(json.dumps({'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')}))


if __name__=='__main__':
    run()
