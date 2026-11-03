"""Freeze the replication runtime and every selected input before qualification."""
import ast,subprocess
from replication_common import *

def run():
    assert not CODE.exists() and not (S/'contract.json').exists()
    preparation=read(S/'data-preparation.json');assert preparation['status']=='passed'
    intent=read(INTENT);assert sha(INTENT)==preparation['intent_sha256']
    inputs=dict(preparation['input_sha256']);inputs[str(S/'data-preparation.json')]=sha(S/'data-preparation.json')
    parent=read(C/'partial-midpoint-v1/contract.json')
    # Bind geometry and original numerical qualification without copying large arrays.
    inputs.update(parent['input_sha256'])
    for d in [2,3]:
        for kind in ['native','affine','selected']:
            path=parent_map(d,kind);inputs[str(path)]=sha(path)
        for path in [C/f'dose/constant-{d}d/u0300000/model.pt',C/f'support4m-projection-v1/native-{d}d.f32.npy',
                     C/f'support4m-projection-v1/initialization-{d}d.f64.npy']:
            inputs[str(path)]=sha(path)
    for path in [parent_map(2,'provider'),ROOT/'supplied-atlas/coordinates.f32.npy',
                 C/'support4m-graph-v1/graph/anchor-vectors.f32.npy',C/'support4m-projection-v1/contract.json',
                 C/'partial-midpoint-v1/post-completion-review-v1.json',
                 Path('/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/models/mlp.py')]:inputs[str(path)]=sha(path)
    dependencies=dict(parent['dependencies'])
    for name in ['support4m-graph-code-v1','affine-bounded-code-v1','affine-bounded-3d200-code-v1','affine-partial-tsne-code-v1']:
        folder=C/name;dependencies[str(folder)]=sha(folder/'manifest.json')
    for directory,h in dependencies.items():
        p=Path(directory);assert sha(p/'manifest.json')==h
        for n,digest in read(p/'manifest.json').items():assert sha(p/n)==digest
    for p,h in inputs.items():guard(True);assert sha(p)==h,p
    source=Path(__file__).parent
    for p in source.glob('*.py'):ast.parse(p.read_text())
    # Import in the same separate-process arrangement used by the real worker.
    for name,interpreter in [(n,'/home/enjalot/code/latent-basemap/.venv/bin/python') for n in ['project_native','gpu_neighbors','gpu_truth']]+[(n,str(C/'tsne-env/bin/python')) for n in ['placement','score_family','watch']]:
        smoke=subprocess.run([interpreter,'-c',f'import {name}'],cwd=source,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1'),
            capture_output=True,text=True,timeout=60)
        assert smoke.returncode==0,(name,smoke.stderr)
    fit=1.5*(read(C/'support4m-graph-v1/preparation-complete.json')['seconds_total']+
             read(C/'density-2m-v1/source-truth/complete.json')['seconds_total'])+180
    whole=fit+480
    assert time.time()+fit<FIT_DEADLINE and time.time()+whole<DEADLINE
    CODE.mkdir()
    for p in source.glob('*.py'):shutil.copy2(p,CODE/p.name)
    write(CODE/'manifest.json',{p.name:sha(p) for p in sorted(CODE.glob('*.py'))})
    write(S/'contract.json',{'status':'registered_before_runtime_qualification_and_new_quality','utc':now(),
        'intent':intent,'intent_sha256':sha(INTENT),'input_sha256':inputs,'dependencies':dependencies,
        'source_import_smoke_passed':True,'conservative_fit_seconds':fit,'conservative_whole_seconds':whole,
        'forecast_basis':'1.5times the measured entire prior4M graph preparation plus fresh5K source-truth cost, then180s projection/setup and480s scoring/wrap. The prior graph cost includes the much larger4M graph and2M placement searches.',
        'final_test_queries_used':False})
    write(S/'execution.json',{'contract_sha256':sha(S/'contract.json'),'manifest_sha256':sha(CODE/'manifest.json')})
    print(json.dumps({'execution':read(S/'execution.json'),'fit_forecast_seconds':fit,'whole_forecast_seconds':whole}))

if __name__=='__main__':run()
