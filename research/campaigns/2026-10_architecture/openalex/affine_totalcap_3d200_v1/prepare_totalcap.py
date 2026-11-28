"""Freeze one final-cap diagnostic before its quality scores are computed."""
import ast
import shutil
import subprocess
from totalcap_common import *

def run():
    started=time.monotonic();guard(rss_gib=4)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if STUDY.exists() or CODE.exists():raise FileExistsError('Preserve total-cap preparation')
    parent=read(PARENT/'summary.json')
    assert read(PARENT/'result-audit.json')['status']=='passed' and read(PARENT/'terminal.json')['all_children_exited']
    assert not alive(read(PARENT/'window.json')['controller'])
    assert all(x['screen_passed'] for x in parent['candidate']['controls'].values())
    assert not parent['candidate']['passes_all_controls_and_geometry']
    assert parent['geometry']['actual_displacement_above5']==8
    checked(RAW,parent['geometry']['coordinate_sha256'])
    paths=[PARENT/n for n in ['contract.json','summary.json','result-audit.json','terminal.json','figures-v1/visual-review.json','maps/ridge010-cap2/complete.json']]
    paths += [ROOT/'validation/query-metadata.json',C/'density-2m-v1/contract.json',C/'density-2m-v1/query_source_rows.u32.npy']
    for folder,path in CONTROL_PATHS:
        paths.append(path)
        for panel in ['original250k','density2m']:
            paths += [folder/panel/n for n in ['score.json','recall.f64.npy','continuity.f64.npy']]
    for folder in [ROOT/'validation/source-truth',C/'density-2m-v1/source-truth']:
        paths += [folder/n for n in ['complete.json','offsets.u64.npy','reference_indices.u32.npy','mass.f64.npy']]
    hashes={}
    for p in paths:guard(rss_gib=4);hashes[str(p)]=sha256(p)
    names=['totalcap.py','totalcap_common.py','qualify_totalcap.py','score_totalcap.py','render_totalcap.py','run_totalcap.py','prepare_totalcap.py']
    for n in names:ast.parse(Path(__file__).with_name(n).read_text())
    CODE.mkdir();STUDY.mkdir()
    for n in names:shutil.copyfile(Path(__file__).with_name(n),CODE/n)
    write_json(CODE/'manifest.json',{n:sha256(CODE/n) for n in names})
    write_json(STUDY/'contract.json',{'status':'fixed_before_new_quality_scores','created_utc':now(),
        'dimension':3,'normal_updates':200,'ridge':.1,'parent_linear_cap_factor':2,'total_cap':5.,
        'controls':CONTROLS,'metrics':METRICS,'family_size':45,'bootstrap_resamples':100000,'bootstrap_seed':2026101779,
        'screen':{'direct':'both B15 gains>=.01 and positive family intervals',
            'translation_and_best':'both B15 gains>=.005 and positive family intervals',
            'first_three_retention':'other7means>=-.005;all12cohort macro differences>=-.01',
            'previous50':'all9means>=-.005;all12cohort macro differences>=-.01',
            'raw200':'all9means>=-.001;all family interval lower bounds>=-.002;all12cohort macro differences>=-.002',
            'geometry':'every persisted FP32 total displacement<=5;unaffected rows byte-identical;separate staged linear and total bounds'},
        'algorithm':'Radially cap final parent displacement in FP64, castFP32, move oversized rounded coordinates inward by nextafter toward base until actual norm<=5; at most16rounds.',
        'program_window_seconds':1200,'additional_storage_plan_gib':1,'cpu_threads':4,
        'input_sha256':hashes,'dependencies':{str(p):sha256(p/'manifest.json') for p in DEPENDENCIES+[C/'affine-bounded-3d200-code-v1']},
        'interpretation':'Adaptive diagnostic after observing eight geometry failures. Existing development queries reused; no independent confirmation and no change to parent result.',
        'automatic_further_extension':False,'final_test_queries_used':False})
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    executable='/home/enjalot/code/latent-basemap/.venv/bin/python'
    result=subprocess.run([executable,'-c','import '+','.join(n[:-3] for n in names)],cwd=CODE,env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    result=subprocess.run([executable,str(CODE/'qualify_totalcap.py')],env=env,capture_output=True,text=True,timeout=180)
    (STUDY/'qualification.log').write_text(result.stdout+result.stderr)
    assert result.returncode==0,result.stderr
    result=subprocess.run([executable,str(CODE/'run_totalcap.py')],env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode!=0 and 'decision.json' in result.stderr
    assert not any((STUDY/n).exists() for n in ['maps','window.json','terminal.json'])
    write_json(STUDY/'preparation.json',{'status':'passed_preparation_only','completed_utc':now(),
        'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json'),
        'math_qualification_sha256':sha256(STUDY/'math-qualification.json'),'imports_and_missing_decision_refusal_passed':True,
        'seconds':time.monotonic()-started,'new_quality_scores_computed':False,'final_test_queries_used':False})
    print(json.dumps({'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')}))

if __name__=='__main__':run()
