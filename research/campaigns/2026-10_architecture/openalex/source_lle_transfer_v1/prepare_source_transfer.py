"""Register one source-space rule at fixed, previously completed trajectories."""
import ast
import shutil
import subprocess
from source_common import *

def run():
    started=time.monotonic();guard()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if STUDY.exists() or CODE.exists():raise FileExistsError('Preserve source-transfer preparation')
    feasibility=read(FEASIBILITY/'complete.json')
    assert feasibility['status']=='passed_geometry_and_timing_only' and not feasibility['new_quality_scores_computed']
    assert feasibility['forecast_with_50pct_margin_seconds']<1200
    checked(Path(__file__).with_name('source_lle.py'),read(FEASIBILITY/'contract.json')['source_code_sha256']['source_lle.py'])
    inputs=dict(feasibility['input_sha256'])
    needed=[FEASIBILITY/'contract.json',FEASIBILITY/'complete.json',ROOT/'validation/query-metadata.json',
        C/'density-2m-v1/contract.json',C/'large-tsne-2m-v1/anchor_store_rows.u32.npy',
        ROOT/'training/uniform-2000000/graph/store_rows.u32.npy',ROOT/'qualified-selection/complete.json',
        C/'large-tsne-2m-v1/graph/complete.json',SEARCH/'complete.json']
    needed += [C/'density-2m-v1'/n for n in ['reference_store_rows.u32.npy','query_store_rows.u32.npy','query_source_rows.u32.npy']]
    for parent in [C/'affine-bounded-v1',C/'affine-totalcap-3d200-v1']:
        assert read(parent/'result-audit.json')['status']=='passed' and read(parent/'terminal.json')['all_children_exited']
        assert read(parent/'summary.json')['candidate']['passes_all_controls_and_geometry']
        assert not alive(read(parent/'window.json')['controller'])
        needed += [parent/n for n in ['contract.json','summary.json','result-audit.json','terminal.json','figures-v1/visual-review.json']]
    for d in [2,3]:
        prior,snapshot,controls=paths(d)
        receipt=read(snapshot/'complete.json')
        assert receipt['completed_updates']==(50 if d==2 else 200)
        checked(snapshot/'anchors.f64.npy',receipt['coordinate_sha256'])
        needed += [prior/'contract.json',prior/'initialization.f64.npy',snapshot/'anchors.f64.npy',snapshot/'complete.json']
        for folder,coords in controls:
            needed.append(coords)
            for panel in ['original250k','density2m']:
                needed += [folder/panel/n for n in ['score.json','recall.f64.npy','continuity.f64.npy']]
    for folder in [ROOT/'validation/source-truth',C/'density-2m-v1/source-truth']:
        needed += [folder/n for n in ['complete.json','offsets.u64.npy','reference_indices.u32.npy','mass.f64.npy']]
    for p in needed:guard();inputs[str(p)]=sha256(p)
    anchors=np.load(C/'large-tsne-2m-v1/anchor_store_rows.u32.npy')
    np.testing.assert_array_equal(anchors,np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy'))
    refs=np.load(C/'density-2m-v1/reference_store_rows.u32.npy');queries=np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    np.testing.assert_array_equal(queries,np.arange(250000,255000))
    assert not np.intersect1d(anchors,np.r_[refs,queries]).size
    assert not np.any((np.r_[refs,queries,anchors]>=255000)&(np.r_[refs,queries,anchors]<260000))
    names=['source_lle.py','source_common.py','qualify_source_transfer.py','score_source_transfer.py',
        'render_source_transfer.py','run_source_transfer.py','prepare_source_transfer.py']
    for n in names:ast.parse(Path(__file__).with_name(n).read_text())
    CODE.mkdir();STUDY.mkdir()
    for n in names:shutil.copyfile(Path(__file__).with_name(n),CODE/n)
    write_json(CODE/'manifest.json',{n:sha256(CODE/n) for n in names})
    write_json(STUDY/'contract.json',{'status':'fixed_before_source_transfer_quality','created_utc':now(),
        'dimensions':[2,3],'normal_steps':{'2':50,'3':200},'source_delta':.1,'source_neighbors':30,
        'source_precision':'same FP32 renormalization of storedFP16 as existinglookup, then FP64 Gram/solve',
        'weights':'G=(X-q)(X-q)^T;lambda=(delta^2/30)trace(G);solve(G+lambda I)u=1;w=u/sum(u);zero-trace fallback uniform',
        'transfer':'Apply same source weights to saved anchor displacements; subtract cosine-softmax mean, clip correction to2sigma; add direct base+mean; final totalcap5 with inwardFP32rounding.',
        'controls':CONTROLS,'metrics':METRICS,'family_size':54,'bootstrap_resamples':100000,'bootstrap_seed':2026101783,
        'screen':{'gain':'both B15 gains>=.01 against direct and>=.005 against translation and affine; positive family intervals',
            'retention':'other7means>=-.005;all12cohort macro differences>=-.01',
            'geometry':'staged correction<=2sigma before final cap; every stored total movement<=5'},
        'mapping_window_seconds':1200,'program_window_seconds':1800,'cpu_threads':4,'host_rss_limit_gib':48,
        'additional_storage_plan_gib':1,'weight_matrix_retained':True,'chunk_rows':256,
        'input_sha256':inputs,'dependencies':{str(p):sha256(p/'manifest.json') for p in DEPENDENCIES},
        'feasibility':feasibility,'interpretation':'Adaptive development experiment; source reconstruction theory does not guarantee displacement quality. Same anchors, lookup and saved trajectories; no LLE eigensolve or paper replication.',
        'automatic_further_extension':False,'final_test_queries_used':False})
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    executable='/home/enjalot/code/latent-basemap/.venv/bin/python'
    result=subprocess.run([executable,'-c','import '+','.join(n[:-3] for n in names)],cwd=CODE,env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    result=subprocess.run([executable,str(CODE/'qualify_source_transfer.py')],env=env,capture_output=True,text=True,timeout=180)
    (STUDY/'qualification.log').write_text(result.stdout+result.stderr);assert result.returncode==0,result.stderr
    result=subprocess.run([executable,str(CODE/'run_source_transfer.py')],env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode!=0 and 'decision.json' in result.stderr
    assert not any((STUDY/n).exists() for n in ['maps','window.json','terminal.json'])
    write_json(STUDY/'preparation.json',{'status':'passed_preparation_only','completed_utc':now(),
        'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json'),
        'math_qualification_sha256':sha256(STUDY/'math-qualification.json'),'imports_and_missing_decision_refusal_passed':True,
        'source_roles_disjoint_and_final_queries_excluded':True,'seconds':time.monotonic()-started,
        'new_quality_scores_computed':False,'final_test_queries_used':False})
    print(json.dumps({'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')}))

if __name__=='__main__':run()
