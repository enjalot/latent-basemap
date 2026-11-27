"""Fixed two-dimension window layout family, registered before development scoring."""
import ast
import difflib
import subprocess
from window_common import *


def run():
    guard(rss_gib=8)
    assert not STUDY.exists() and not CODE.exists()
    for study in [GRAPH,PREFLIGHT]:
        assert read(study/'terminal.json')['status']=='complete'
        assert read(study/'independent-array-audit.json')['status']=='passed'
        assert read(study/'independent-array-audit.json')['graph_gate_reproduced']
        for name in ['launch.json','worker-launch.json']:
            launch=read(study/name);proc=Path('/proc',str(launch['pid']),'stat')
            assert not proc.exists() or proc.read_text().rsplit(')',1)[1].split()[19]!=str(launch['start_ticks'])
    assert read(PREFLIGHT/'complete.json')['sampled_graph_gate_passed']
    assert read(GRAPH/'complete.json')['all256_window_graphs_pass_unchanged_gate']
    assert shutil.disk_usage(C).free>152*2**30
    needed=[]
    for study in [GRAPH,PREFLIGHT]:
        needed += [study/name for name in ['contract.json','complete.json','terminal.json','independent-array-audit.json']]
    for d in [2,3]:
        for k in range(128):
            folder=GRAPH/'graphs'/f'{d}d-c{k:03d}';receipt=read(folder/'complete.json')
            needed.append(folder/'complete.json')
            for name,digest in receipt['files'].items():
                checked(folder/name,digest);needed.append(folder/name)
        for k in [0,64]:
            folder=PREFLIGHT/f'{d}d-c{k:03d}';receipt=read(folder/'complete.json')
            needed.append(folder/'complete.json')
            for name,digest in receipt['files'].items():
                checked(folder/name,digest);needed.append(folder/name)
        needed.extend([COVERAGE/f'windows-{d}d.u32.npy',COVERAGE/f'centers-{d}d.f64.npy'])
    needed += [COVERAGE/'training-coverage.json',COVERAGE/'independent-audit.json',
        C/'large-tsne-2m-v1/graph/anchor-vectors.f32.npy',C/'large-tsne-2m-v1/graph/complete.json',
        ROOT/'training/uniform-2000000/graph/store_rows.u32.npy']
    needed += [SEARCH/name for name in ['nearest.u32.npy','cosine.f32.npy','complete.json']]
    for name in ['nearest.u32.npy','cosine.f32.npy']:checked(SEARCH/name,read(SEARCH/'complete.json')['files'][name])
    needed += [ROOT/'validation/query-metadata.json',ROOT/'qualified-selection/complete.json',C/'density-2m-v1/contract.json']
    group_counts={}
    for d in [2,3]:
        p=paths(d);assert read(p['leader']/'result-audit.json')['status']=='passed'
        needed += [p['direct'],p['direct'].parent/'complete.json',p['native'],p['incumbent_map'],p['incumbent_map'].parent/'complete.json',p['leader']/'result-audit.json',MATH_PATHS[d]]
        for folder in [C/f'native-local-cap-v1/control-{d}d',p['incumbent_scores']]:
            for panel in ['original250k','density2m']:
                needed.extend(folder/panel/name for name in ['score.json','recall.f64.npy','continuity.f64.npy'])
        centers=np.load(COVERAGE/f'centers-{d}d.f64.npy')
        positions=np.load(p['direct'],mmap_mode='r')[-5000:].astype(np.float64)
        two=np.sort(np.linalg.norm(positions[:,None,:]-centers[None,:,:],axis=2),axis=1)[:,:2]
        assert np.all(two[:,1]>0)
        seam=two[:,0]/two[:,1]>.8;assert 50<=seam.sum()<=4950
        group_counts[str(d)]={'seam':int(seam.sum()),'interior':int((~seam).sum())}
    needed += [C/'density-2m-v1'/name for name in ['reference_store_rows.u32.npy','query_store_rows.u32.npy','query_source_rows.u32.npy']]
    for folder in [ROOT/'validation/source-truth',C/'density-2m-v1/source-truth']:
        needed.extend(folder/name for name in ['complete.json','offsets.u64.npy','reference_indices.u32.npy','mass.f64.npy'])
    inputs={str(path):sha256(path) for path in needed}
    ids=np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy')
    refs=np.load(C/'density-2m-v1/reference_store_rows.u32.npy')
    queries=np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    np.testing.assert_array_equal(queries,np.arange(250000,255000))
    assert ids.shape==(2000000,) and ids.min()>=260000 and np.intersect1d(ids,np.r_[refs,queries]).size==0
    dependencies=DEPENDENCIES+[MATH_PATHS[2].parent,MATH_PATHS[3].parent,VENDOR,C/'local-window-preflight-code-v2']
    for directory in dependencies:
        for name,digest in read(directory/'manifest.json').items():checked(directory/name,digest)
    source=Path(__file__).parent
    for path in source.glob('*.py'):ast.parse(path.read_text())
    STUDY.mkdir()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMBA_NUM_THREADS='4',NUMBA_CACHE_DIR=str(STUDY/'numba-cache'),PYTHONDONTWRITEBYTECODE='1')
    for interpreter,modules in [(Path('/home/enjalot/code/latent-basemap/.venv/bin/python'),'window_common,score,stitch_audit,render,run'),(Path('/data/latent-basemap/umap06dev-env/bin/python'),'fit')]:
        result=subprocess.run([str(interpreter),'-c','import '+modules],cwd=source,env=env,capture_output=True,text=True,timeout=90)
        assert result.returncode==0,result.stderr
    parent=C/'support4m-refinement-code-v1'
    pairs=[('support_common.py','window_common.py'),('score.py','score.py'),('render.py','render.py'),('run.py','run.py')]
    write_json(source/'parent-source-provenance.json',{str(parent/old):sha256(parent/old) for old,new in pairs})
    (source/'source-adaptation.patch').write_text(''.join(''.join(difflib.unified_diff((parent/old).read_text().splitlines(True),(source/new).read_text().splitlines(True),fromfile=str(parent/old),tofile=new)) for old,new in pairs))
    CODE.mkdir()
    for path in source.iterdir():
        if path.is_file() and path.suffix in ['.py','.json','.patch']:shutil.copy2(path,CODE/path.name)
    write_json(CODE/'manifest.json',{path.name:sha256(path) for path in sorted(CODE.iterdir()) if path.is_file()})
    plan={'status':'registered','registered_utc':now(),
        'hypothesis':'Training-only local layouts may transfer finer neighborhoods while retaining the native large-scale frame; boundaries are explicitly checked.',
        'training_anchors':2000000,'dimensions':[2,3],'windows_each_dimension':128,'window_points':47059,'epochs_each_window':200,
        'recipe':'Exact local development UMAP/PyNNDescent source snapshot; supplied audited CAGRA NN15; Adam200epochs,4threads,seed=centerID,native-centered/maxabs*10 initialization; all optimizer settings inherited unchanged from successful preflight2.',
        'engine_upstream_revision_unverified':True,'preflight2_math_worker_sha256':sha256(C/'local-window-preflight-code-v2/local_math.py'),
        'initialization_library_note':'Engine additionally recenters and rescales each axis by its 5%-95% interval; unchanged supplied-array path in frozen local source.',
        'alignment':'Gaussian native-distance weights; weighted orthogonal similarity allowing reflections and positive scale; independent saved all-row reconstruction.',
        'stitch':'Each training point uses its nearest center among containing windows,lowerID breaks exactties; uncovered stays native. Four completed preflight windowfits reused after binding checks.',
        'transfer':'Same global source30neighbors,cosine softmax/.05,ridge.1 local affine,linear2sigma bound,finaltotalcap5; translation+cap5 diagnostic.',
        'controls':CONTROLS,'primary_controls':['direct','incumbent'],'translation_is_diagnostic_only':True,
        'metrics':METRICS,'family_size':54,'bootstrap_resamples':100000,'bootstrap_seed':2026101815,
        'screen':'Both B15 gains>=.01direct and>=.005retainedp100affine withpositive54family95lower; othermetrics>=-.005,cohortmacros>=-.01,totalmovement<=5; native seam and interior groups each lose no more than.01 on any9metrics against each primarycontrol.',
        'boundary_definition':'Native development point nearest/secondnearest center distance ratio>.8; masks fixed before new quality. Point-retention guards,not additional confidence intervals.',
        'boundary_group_counts_before_fit':group_counts,
        'interpretation':'Exploratory reused development,one local seed perwindow. Different optimizer,affinities and locality than globaltSNE; not a causal tiling-only estimate or a reproduction of transductive sideprobe.',
        'fit_timing':'Successful supplied-graph preflight first+127*second window costs perdimension,50percent+600seconds,checked against fixed2hourfitwindow.',
        'no_automatic_further_extension':True,'final_test_queries_used':False,'GPU_used':False,
        'CPU_threads':4,'maximum_RSS_gib':12,'minimum_available_host_gib':16,'minimum_free_disk_gib':150,
        'additional_storage_plan_gib':0,'covered_by_window_graph_and_followup4GiB':True,
        'dependencies':{str(path):sha256(path/'manifest.json') for path in dependencies},'input_sha256':inputs}
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    write_json(STUDY/'preparation.json',{'status':'passed','completed_utc':now(),'contract_sha256':sha256(STUDY/'contract.json'),
        'all_graph_and_preflight_hashes_and_audits_bound':True,'source_geometry_and_evaluation_roles_disjoint':True,
        'seam_masks_fixed_before_new_quality':group_counts,'both_runtime_imports_passed':True,'no_new_quality_scores':True,'final_test_queries_used':False})
    print(read(STUDY/'execution.json'))


if __name__=='__main__':run()
