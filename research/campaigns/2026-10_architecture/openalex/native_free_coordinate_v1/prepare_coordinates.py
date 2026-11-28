"""Bind fixed settings, qualified inputs, separate diagnostics and resource window."""
import ast
import shutil
import subprocess
from coordinate_common import *

def run():
    started=time.monotonic();guard()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if STUDY.exists() or CODE.exists():raise FileExistsError('Preserve native-coordinate preparation')
    intent=read(INTENT)
    assert intent['family_size']==162 and intent['bootstrap_seed']==2026101797
    assert intent['optimization']['milestones']==MILESTONES and intent['optimization']['learning_rate']==.01
    for p,h in intent['evidence_sha256'].items():checked(p,h)
    preflight=INTENT.parent/'loss-preflight.json';pf=read(preflight)
    assert pf['status']=='passed'
    checked(Path(__file__).with_name('qualify_coordinates.py'),pf['worker_sha256'])
    checked(Path(__file__).with_name('coordinate_optimizer.py'),pf['optimizer_sha256'])
    allpaths=[INTENT,preflight,*map(Path,intent['evidence_sha256']),PREDECESSOR/'contract.json',
        GRAPH/'complete.json',GRAPH/'store_rows.u32.npy',GRAPH/'neighbors.u32.npy',
        C/'large-tsne-2m-v1/anchor_store_rows.u32.npy',ROOT/'validation/query-metadata.json',
        ROOT/'qualified-selection/complete.json',C/'density-2m-v1/contract.json',
        SEARCH/'complete.json',SEARCH/'nearest.u32.npy',SEARCH/'cosine.f32.npy',
        C/'refinement-dose-v1/preparation-checks/complete.json',C/'refinement-dose-v1/contract.json',
        C/'affine-bounded-v1/math-qualification.json',C/'affine-bounded-3d200-v1/math-qualification.json',
        C/'affine-totalcap-3d200-v1/math-qualification.json']
    allpaths += [C/'density-2m-v1'/n for n in ['reference_store_rows.u32.npy','query_store_rows.u32.npy','query_source_rows.u32.npy']]
    for folder in [ROOT/'validation/source-truth',C/'density-2m-v1/source-truth']:
        allpaths += [folder/n for n in ['complete.json','offsets.u64.npy','reference_indices.u32.npy','mass.f64.npy']]
    allpaths += [TRAINING/n for n in ['contract.json','summary.json','result-audit.json','identity-audit.json',
        'truth-complete.json','offsets.u64.npy','truth_indices.u32.npy','truth_mass.f64.npy',
        'reference_store_rows.u32.npy','query_store_rows.u32.npy','training_query_indices.u32.npy']]
    for d in [2,3]:
        p=paths(d)
        for n in ['summary.json','result-audit.json','terminal.json','figures-v1/visual-review.json']:allpaths.append(p['leader']/n)
        assert read(p['leader']/'terminal.json')['all_children_exited']
        assert read(p['leader']/'result-audit.json')['status']=='passed'
        assert not alive(read(p['leader']/'window.json')['controller'])
        allpaths += [p['direct'],p['direct'].parent/'complete.json',p['native'],TRAINING/f'native-{d}d-complete.json',
            TRAINING/f'native-{d}d-recall.f64.npy',p['incumbent_map'],p['incumbent_map'].parent/'complete.json']
        for folder in [C/f'native-local-cap-v1/control-{d}d',p['incumbent_scores']]:
            for panel in ['original250k','density2m']:
                allpaths += [folder/panel/n for n in ['score.json','recall.f64.npy','continuity.f64.npy']]
    inputs={}
    for p in dict.fromkeys(allpaths):guard();inputs[str(p)]=sha256(p)
    graph=read(GRAPH/'complete.json');assert graph['status']=='passed'
    for n in ['neighbors.u32.npy','store_rows.u32.npy']:checked(GRAPH/n,graph['files'][n]['sha256'])
    ids=np.load(GRAPH/'store_rows.u32.npy');np.testing.assert_array_equal(ids,np.load(C/'large-tsne-2m-v1/anchor_store_rows.u32.npy'))
    refs=np.load(C/'density-2m-v1/reference_store_rows.u32.npy');queries=np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    assert len(ids)==2000000 and ids.min()>=260000 and not np.intersect1d(ids,np.r_[refs,queries]).size
    np.testing.assert_array_equal(queries,np.arange(250000,255000));assert not np.any((refs>=255000)&(refs<260000))
    selected=np.load(TRAINING/'training_query_indices.u32.npy');mask=np.ones(len(ids),bool);mask[selected]=False
    assert len(selected)==len(np.unique(selected))==512
    np.testing.assert_array_equal(ids[mask],np.load(TRAINING/'reference_store_rows.u32.npy'))
    np.testing.assert_array_equal(ids[selected],np.load(TRAINING/'query_store_rows.u32.npy')[:512])
    assert read(TRAINING/'result-audit.json')['status']=='passed'
    for n,h in read(TRAINING/'truth-complete.json')['files'].items():checked(TRAINING/n,h)
    replay=read(C/'refinement-dose-v1/preparation-checks/complete.json');old=read(C/'refinement-dose-v1/contract.json')
    for d in [2,3]:
        p=paths(d);checked(p['native'],read(TRAINING/f'native-{d}d-complete.json')['files'][p['native'].name])
        checked(p['direct'],read(p['direct'].parent/'complete.json')['coordinate_sha256'])
        checked(p['incumbent_map'],read(p['incumbent_map'].parent/'complete.json')['coordinate_sha256'])
        witness=next(r for r in replay['map_replays'] if r['dimension']==d)
        assert witness['all2005000_incumbent_positions_bit_identical'] and witness['all2005000_zero_motion_positions_bit_identical']
        for q in [p['native'],p['direct'],p['incumbent_map'],SEARCH/'nearest.u32.npy',SEARCH/'cosine.f32.npy']:
            assert old['input_sha256'][str(q)]==inputs[str(q)]
    fixture=np.arange(6*4*5*9).reshape(6,4,5,9);matrix=np.column_stack([-np.eye(3,dtype=np.int64),np.ones(3,dtype=np.int64)])
    left=np.concatenate([fixture[i,3]-fixture[i,k] for i in range(6) for k in range(3)],axis=1)
    right=np.concatenate([np.einsum('ck,kqm->qcm',matrix,fixture[i]).reshape(5,27) for i in range(6)],axis=1)
    np.testing.assert_array_equal(left,right);assert left.shape==(5,162)
    names=['coordinate_common.py','coordinate_optimizer.py','qualify_coordinates.py','train_coordinates.py',
        'score_coordinates.py','render_coordinates.py','run_coordinates.py','prepare_coordinates.py']
    for n in names:ast.parse(Path(__file__).with_name(n).read_text())
    CODE.mkdir();STUDY.mkdir()
    for n in names:shutil.copyfile(Path(__file__).with_name(n),CODE/n)
    write_json(CODE/'manifest.json',{n:sha256(CODE/n) for n in names})
    dependencies=DEPENDENCIES+[C/'affine-bounded-code-v1',C/'affine-bounded-3d200-code-v1',
        C/'refinement-dose-code-v1',C/'training-generalization-code-v1']
    plan=dict(intent,prepared_utc=now(),intent_sha256=sha256(INTENT),metrics=METRICS,input_sha256=inputs,
        dependencies={str(p):sha256(p/'manifest.json') for p in dependencies},
        inherited_transfer_qualification='Pinned unchanged2D/3Daffine andtotalcapmath; previousall2.005Mzero/incumbentpositionsreplay; eachnewmapreceivesfreshallrowgeometry/scalar/metric/bootstrapchecks.')
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH='/home/enjalot/code/latent-basemap')
    exe='/home/enjalot/code/latent-basemap/.venv/bin/python'
    result=subprocess.run([exe,'-c','import '+','.join(n[:-3] for n in names)],cwd=CODE,env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    result=subprocess.run([exe,str(CODE/'qualify_coordinates.py')],env=env,capture_output=True,text=True,timeout=180)
    (STUDY/'cpu-qualification.log').write_text(result.stdout+result.stderr)
    assert result.returncode==0,result.stderr
    assert read(STUDY/'cpu-qualification.json')['status']=='passed'
    result=subprocess.run([exe,str(CODE/'run_coordinates.py')],env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode!=0 and 'decision.json' in result.stderr
    assert not any((STUDY/n).exists() for n in ['fits','maps','window.json','terminal.json'])
    write_json(STUDY/'preparation.json',{'status':'passed_preparation_only','completed_utc':now(),
        'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json'),
        'cpu_qualification_sha256':sha256(STUDY/'cpu-qualification.json'),'inputs_and_disjoint_roles_rechecked':True,
        'all162_contrast_signs_checked':True,'separate_training_probe_roles_bound':True,
        'imports_and_missing_decision_refusal_passed':True,'unchanged_transfer_math_qualification_reused':True,
        'seconds':time.monotonic()-started,'GPU_qualification_required_before_production':True,
        'new_quality_scores_computed':False,'final_test_queries_used':False})
    print(json.dumps(read(STUDY/'execution.json')))

if __name__=='__main__':run()
