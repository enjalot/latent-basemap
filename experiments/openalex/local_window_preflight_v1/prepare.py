"""Register a bounded training-only feasibility check, preserving local engine sources."""
import ast
import subprocess
from common import *


def run():
    assert not STUDY.exists() and not CODE.exists() and not VENDOR.exists()
    assert time.time() < 1792283127-1800
    assert memory_available() > 24*2**30 and shutil.disk_usage(C).free > 151*2**30
    assert read(COVERAGE/'terminal.json')['status']=='complete'
    assert read(COVERAGE/'independent-audit.json')['status']=='passed'
    coverage=read(COVERAGE/'training-coverage.json')
    needed=[COVERAGE/name for name in ['contract.json','terminal.json','independent-audit.json','training-coverage.json']]
    needed += [ROOT/'training/uniform-2000000/graph/store_rows.u32.npy',GRAPH/'anchor-vectors.f32.npy',GRAPH/'complete.json']
    for d in [2,3]:
        for name,field in [(f'centers-{d}d.f64.npy','center_sha256'),(f'windows-{d}d.u32.npy','windows_sha256')]:
            assert sha(COVERAGE/name)==coverage['dimensions'][str(d)][field]
            needed.append(COVERAGE/name)
        needed += [C/f'training-generalization-v1/native-{d}d-training.f32.npy',C/f'training-generalization-v1/native-{d}d-complete.json']
    assert sha(GRAPH/'anchor-vectors.f32.npy')==read(GRAPH/'complete.json')['files']['anchor-vectors.f32.npy']
    inputs={str(path):sha(path) for path in needed}
    assert inputs[str(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy')]=='422e914d6c36a79dab82a3e608ca32813148f7aea0a9693688d14aaaafcfdf2a'
    source=Path(__file__).parent
    for path in source.glob('*.py'):ast.parse(path.read_text())
    # Preserve the actual installed local development build, not a version label.
    installed=Path('/data/latent-basemap/umap06dev-env/lib/python3.12/site-packages')
    VENDOR.mkdir()
    original={}
    for package in ['umap','pynndescent']:
        for path in sorted((installed/package).rglob('*.py')):
            relative=path.relative_to(installed)
            target=VENDOR/relative;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target);original[str(path)]=sha(path)
            assert sha(target)==original[str(path)]
    for name in ['METADATA','direct_url.json','licenses/LICENSE.txt']:
        path=installed/'umap_learn-0.6.0.dist-info'/name
        target=VENDOR/'distribution'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target);original[str(path)]=sha(path)
    write(VENDOR/'source-provenance.json',{'captured_utc':now(),'original_files':original,
        'origin':read(installed/'umap_learn-0.6.0.dist-info/direct_url.json'),
        'upstream_git_revision_verified':False,'original_local_source_directory_missing':True,
        'description':'Exact source snapshot of installed local development UMAP0.6+PyNNDescent; do not call it an independently verified upstream release.'})
    write(VENDOR/'manifest.json',{str(path.relative_to(VENDOR)):sha(path) for path in sorted(VENDOR.rglob('*')) if path.is_file()})
    CODE.mkdir();STUDY.mkdir()
    for path in source.iterdir():
        if path.is_file() and path.suffix in ['.py','.json','.patch']:shutil.copy2(path,CODE/path.name)
    write(CODE/'manifest.json',{path.name:sha(path) for path in sorted(CODE.iterdir()) if path.is_file()})
    plan={'status':'registered','registered_utc':now(),'purpose':'Training-only full-size window timing and source-neighbor quality; no development evaluation or full2M layout admission.',
        'fixed_windows':[[2,0],[2,64],[3,0],[3,64]],'window_points':47059,'training_anchors':2000000,
        'window_source':'Completed128-center native300K training-only coverage preflight; exact saved rows/centers unchanged.',
        'source_features':'Completed2M graph normalized original-half vectors promoted FP32; only training row IDs loaded.',
        'recipe':'Local development UMAP snapshot,cosineNN15,Adam200epochs,n_jobs4,seed=centerID,centered native/maxabs*10 init,default documented remaining parameters pinned in local_math.py.',
        'alignment':'Gaussian weights exp(-(native distance/median distance)^2); weighted orthogonal similarity with reflection allowed,positive scale; scalar/Scipy fixtures before fit.',
        'graph_audit':'32fixed training queries perwindow; exact FP64cosine k14 excluding self,complete1e-12 boundaryties; stored graph-distance witnesses.',
        'graph_gate':'Each window mean source k14 recall>=.95 and p10>=.9; distance error<2e-6.',
        'timing_rule':'Perdimension first-window cost plus127*fixed second-window cost; total plus50percent and600seconds. Full-study admission requires a separate time/resource and quality contract.',
        'no_development_quality_read':True,'final_test_queries_used':False,'GPU_used':False,
        'CPU_threads':4,'RSS_limit_gib':12,'minimum_available_host_gib':16,'minimum_free_disk_gib':150,
        'elapsed_limit_seconds':1200,'additional_storage_plan_gib':1,
        'storage_includes_vendor_source_jit_cache_and_four_window_artifacts':True,
        'vendor_manifest_sha256':sha(VENDOR/'manifest.json'),'input_sha256':inputs}
    write(STUDY/'contract.json',plan)
    write(STUDY/'execution.json',{'contract_sha256':sha(STUDY/'contract.json'),'manifest_sha256':sha(CODE/'manifest.json')})
    write(STUDY/'window.json',{'created_utc':now(),'deadline_timestamp':min(time.time()+1200,1792283127-600)})
    print(read(STUDY/'execution.json'))


if __name__=='__main__':run()
