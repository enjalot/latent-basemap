"""Freeze the fixed-anchor transfer comparison before its geometry qualification."""
import ast
import shutil
import subprocess
from affine_transfer_common import *


def run():
    started=time.monotonic(); assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if STUDY.exists() or CODE.exists():
        raise FileExistsError('Preserve prior affine-transfer preparation')
    guard(rss_gib=4)
    names=['affine_displacement.py','affine_transfer_common.py','qualify_affine_transfer.py',
           'score_affine_transfer.py','run_affine_transfer.py','render_affine_transfer.py','prepare_affine_transfer.py']
    for name_ in names:
        ast.parse(Path(__file__).with_name(name_).read_text())
    assert read(PRIOR/'result-audit.json')['status']=='passed'
    assert read(PRIOR/'terminal.json')['all_children_exited']
    assert read(AFFINE/'terminal.json')['all_children_exited']
    assert read(AFFINE/'result-audit.json')['status']=='passed'
    paths=[UNCAPPED,UNCAPPED.parent/'complete.json',AFFINE/'contract.json',AFFINE/'summary.json',
        AFFINE/'result-audit.json',AFFINE/'terminal.json',AFFINE/'figures-v1/visual-review.json',
        AFFINE/'geometry-diagnostic-v1/complete.json',NATIVE,DIRECT,TRANSLATION,SNAPSHOT/'anchors.f64.npy',SNAPSHOT/'state.pkl',SNAPSHOT/'complete.json',
        PRIOR/'initialization.f64.npy',PRIOR/'contract.json',PRIOR/'fit/contract.json',
        PRIOR/'full-restart-qualification.json',PRIOR/'summary.json',PRIOR/'result-audit.json',
        PRIOR/'terminal.json',PRIOR/'figures-v1/visual-review.json',TRANSLATION.parent/'complete.json',
        DIRECT.parent/'complete.json',C/'training-generalization-v1/native-2d-complete.json',
        C/'training-generalization-v1/identity-audit.json',C/'density-2m-v1/contract.json',
        ROOT/'validation/query-metadata.json',ROOT/'qualified-selection/complete.json',
        ROOT/'training/uniform-2000000/graph/store_rows.u32.npy',
        C/'large-tsne-2m-v1/anchor_store_rows.u32.npy',SEARCH/'complete.json',
        SEARCH/'nearest.u32.npy',SEARCH/'cosine.f32.npy']
    paths += [C/'density-2m-v1'/n for n in ['reference_store_rows.u32.npy','query_store_rows.u32.npy','query_source_rows.u32.npy']]
    for folder in [ROOT/'validation/source-truth',C/'density-2m-v1/source-truth']:
        paths += [folder/n for n in ['complete.json','offsets.u64.npy','reference_indices.u32.npy','mass.f64.npy']]
    for panel in ['original250k','density2m']:
        for folder in [C/'native-local-cap-v1/control-2d'/panel,PRIOR/'scores/i00050-uncapped'/panel,AFFINE/'scores/ridge010'/panel]:
            paths += [folder/n for n in ['score.json','recall.f64.npy','continuity.f64.npy']]
    inputs={}
    for path in paths:
        guard(rss_gib=4);inputs[str(path)]=sha256(path)
    checked(NATIVE,read(C/'training-generalization-v1/native-2d-complete.json')['files'][NATIVE.name])
    checked(DIRECT,read(DIRECT.parent/'complete.json')['coordinate_sha256'])
    checked(TRANSLATION,read(TRANSLATION.parent/'complete.json')['coordinate_sha256'])
    checked(UNCAPPED,read(UNCAPPED.parent/'complete.json')['coordinate_sha256'])
    checked(SNAPSHOT/'state.pkl',read(SNAPSHOT/'complete.json')['checkpoint_sha256'])
    checked(SNAPSHOT/'anchors.f64.npy',read(SNAPSHOT/'complete.json')['coordinate_sha256'])
    ids=np.load(C/'large-tsne-2m-v1/anchor_store_rows.u32.npy')
    np.testing.assert_array_equal(ids,np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy'))
    assert len(ids)==2000000 and ids.min()>=260000
    refs=np.load(C/'density-2m-v1/reference_store_rows.u32.npy');queries=np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    assert not np.intersect1d(ids,np.concatenate([refs,queries])).size
    np.testing.assert_array_equal(queries,np.arange(250000,255000))
    assert not np.any((refs>=255000)&(refs<260000))
    # A small sign-sensitive oracle audits the prospective comparison ordering.
    fixture=np.arange(4*3*9).reshape(4,3,9)
    delta=np.concatenate([fixture[j]-fixture[k] for j in [3] for k in [0,1,2]],axis=1)
    matrix=np.array([[-1,0,0,1],[0,-1,0,1],[0,0,-1,1]])
    np.testing.assert_array_equal(delta,np.einsum('ck,kqm->qcm',matrix,fixture).reshape(3,27))
    CODE.mkdir();STUDY.mkdir()
    for name_ in names:
        shutil.copyfile(Path(__file__).with_name(name_),CODE/name_)
    write_json(CODE/'manifest.json',{n:sha256(CODE/n) for n in names})
    plan={'status':'prepared_before_geometry_qualification_and_scoring','created_utc':now(),
        'hypothesis':'Bounding the linear correction by twice the local RMS centered anchor movement may remove rare extrapolation without losing the affine-transfer gain.',
        'registration_timing':'After audited ridge0.1 affine success and rare-outlier diagnosis; before any bounded candidate quality score. One fixed multiplier, no cap sweep.',
        'dimension':2,'training_anchors':2000000,'snapshot_normal_updates':50,'ridges':RIDGES,
        'geometry':'Native300K anchor positions; movements=(refined50-initial)/the original RMS scale.',
        'rule':'Use the original ridge0.1 centered local fit. Let sigma_delta be weighted RMS centered anchor displacement. Radially clip only the linear correction to norm<=2*sigma_delta; preserve weighted translation. Add both to direct coordinates.',
        'regularization':'lambda=.1; linear cap factor2 fixed from the documented rare-extrapolation failure. Scale/rotation equivariant. It is a geometric heuristic, not a probabilistic guarantee. Zero movement variance leaves translation unchanged; zero coordinate variance gives weighted translation.',
        'controls':['directnative300K','fixed50_uncapped_weighted_translation','fixed50_ridge010_uncapped'],
        'metrics':METRICS,'family_size':27,'bootstrap_resamples':100000,'bootstrap_seed':2026101767,
        'contrasts':'One bounded candidate versus three controls times nine metrics; all27 share the correction.',
        'screen':'Against direct/translation retain prior gain-and-retention rules. Against uncapped affine require all9mean changes>=-.001, all9family95lower bounds>=-.002, and12cohort-macro changes>=-.002. Geometry requires every linear term<=2sigma_delta and no evaluated displacement>5map units. Overall requires every screen.',
        'incremental_threshold_rationale':'Keep established practical gains; allow at most0.1percentage-point mean loss and0.2point interval/cohort loss versus the unbounded winner. The5unit geometry threshold comes from the recorded outlier diagnosis, not quality labels.',
        'qualification':'Independent augmented-design least squares; zero motion including signed zero; translation,rotation,scale,neighbor order andcoordinate-frame checks; known affine motion; degenerate/collinear geometry; all2005000zero-motion rows.',
        'interpretation':'MLS-inspired local displacement adaptation, not paper replication or LAMP. Finite source-neighbor weights and ridge do not inherit exact-control interpolation or smoothness. One adaptively chosen trajectory and reused development queries.',
        'source_paper':'https://people.engr.tamu.edu/schaefer/research/mls.pdf',
        'source_paper_sha256':'d3775d00d11a44458f8b489527ea9bdf94f7de7018b6ca3d8a619a5ceacf17a5',
        'input_sha256':inputs,'dependencies':{str(p):sha256(p/'manifest.json')
            for p in DEPENDENCIES+[C/'affine-transfer-code-v1']},
        'wait_for_actual_exit':[read(PRIOR/'window.json')['controller'],read(AFFINE/'window.json')['controller']],
        'program_window_seconds':900,'CPU_threads':4,'RSS_limit_gib':8,
        'available_host_floor_gib':16,'free_disk_floor_gib':150,
        'additional_storage_plan_gib':1,'campaign_storage_plan_gib':213.89,
        'no_automatic_promotion_or_further_extension':True,'GPU_used':False,'new_training_updates':0,
        'final_test_queries_used':False,'deadline_utc':'2026-10-18T00:25:27Z'}
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),
        'manifest_sha256':sha256(CODE/'manifest.json'),'controller':str(CODE/'run_affine_transfer.py')})
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    executable='/home/enjalot/code/latent-basemap/.venv/bin/python'
    modules='import importlib; [importlib.import_module(m) for m in '+repr([n[:-3] for n in names])+']'
    result=subprocess.run([executable,'-c',modules],cwd=CODE,env=env,text=True,capture_output=True,timeout=60)
    if result.returncode:raise RuntimeError('Frozen imports failed:'+result.stderr)
    result=subprocess.run([executable,str(CODE/'qualify_affine_transfer.py')],env=env,text=True,capture_output=True,timeout=240)
    (STUDY/'qualification.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Affine geometry qualification failed:'+result.stderr)
    assert read(STUDY/'math-qualification.json')['status']=='passed'
    result=subprocess.run([executable,str(CODE/'run_affine_transfer.py')],env=env,text=True,capture_output=True,timeout=60)
    assert result.returncode!=0 and 'decision.json' in result.stderr
    assert not any((STUDY/n).exists() for n in ['window.json','maps','terminal.json'])
    write_json(STUDY/'preparation.json',{'status':'passed_preparation_only','completed_utc':now(),
        'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json'),
        'math_qualification_sha256':sha256(STUDY/'math-qualification.json'),
        'input_bytes_rehashed':True,'disjoint_ID_roles_rechecked':True,'all27_contrast_signs_checked':True,
        'frozen_imports_and_missing_decision_refusal_pass':True,'new_quality_scores_computed':False,
        'seconds':time.monotonic()-started,'final_test_queries_used':False})
    print(json.dumps({'seconds':time.monotonic()-started,'contract_sha256':sha256(STUDY/'contract.json'),
                      'manifest_sha256':sha256(CODE/'manifest.json')}))


if __name__=='__main__':
    run()
