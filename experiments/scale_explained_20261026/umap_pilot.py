"""Qualify the negative-window treatment and fixed initialization before scale fits."""
from .common import *
from .jobs import enqueue,spec
import ast
import sys

REG=ROOT/'registrations/umap-window-control-pilot-v1.json'
OUT=ROOT/'reports/umap-window-control-pilot-v1.json'


def register():
    parent=REPO/'experiments/benchmark_20261019/run.py'
    derived=Path(__file__).with_name('umap_fit.py')
    def constructor(path):
        tree=ast.parse(path.read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='UMAP']
        assert len(calls)==1
        return {k.arg:ast.unparse(k.value) for k in calls[0].keywords}
    old,new=constructor(parent),constructor(derived)
    assert set(new)-set(old)=={'negative_selection_range'}
    assert all(new[k]==v for k,v in old.items())
    runtime_path=PRIOR/'benchmarks/openalex-denseon/4m/specs/U2-d.admission-v2.runtime.json'
    runtime=read(runtime_path)
    immutable(REG,dict(status='registered',source=bind(__file__),parent=bind(parent),runner=bind(derived),
        runtime=bind(runtime_path),fixture=dict(rows=1024,dimensions=16,neighbors_including_self=16,epochs=30,seed=42),
        treatments=[dict(name='implicit_default',window=None),dict(name='explicit_default',window=200000),dict(name='fraction01',window=102)],
        gates=['Implicit and explicit200k default coordinates must be bitwise identical.',
               'All treatments must receive bitwise identical post-initialization optimizer input.',
               'Fractional window must affect numerical output; all outputs finite.',
               'Production constructor differs only by the explicit negative-window argument.'],
        purpose='Implementation qualification, not evidence about research quality or large-support effects.'))
    value=spec('umap-window-control-pilot-v1',MODULE+'.umap_pilot',['run'],threads=4,memory=6,
        seconds=900,disk=.05,fit=True,python=runtime['base_python'],outputs=[OUT])
    value['env']={'PYTHONPATH':runtime['overlay_path']+os.pathsep+str(REPO),
                  'LD_LIBRARY_PATH':runtime['mkl_library_directory']}
    enqueue(value,dependencies=[{**bind(REG),'status':'registered'}])


def run():
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
        os.environ[key]='1'
    import numpy as np
    from scipy.spatial.distance import cdist
    import scipy
    import umap
    import umap.umap_ as impl
    import umap.layouts as layouts
    reg=read(REG);assert reg['source']==bind(__file__);checked(reg['runner'])
    runtime=read(checked(reg['runtime']))
    assert umap.__version__=='0.6.0' and scipy.__version__=='1.18.0'
    assert Path(scipy.__file__).resolve().is_relative_to(runtime['overlay_path'])
    rng=np.random.default_rng(42);x=rng.normal(size=(1024,16)).astype(np.float32)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    distance=cdist(x,x,metric='cosine');np.fill_diagonal(distance,-1)
    indices=np.argsort(distance,axis=1,kind='stable')[:,:16].astype(np.int32)
    distances=np.maximum(np.take_along_axis(distance,indices,axis=1),0).astype(np.float32)
    initial=rng.normal(scale=1e-4,size=(1024,2)).astype(np.float32)
    folder=ROOT/'data/umap-window-pilot';folder.mkdir(parents=True,exist_ok=True)
    outputs={};starts={};records=[]
    original=impl.optimize_layout_euclidean
    for treatment in reg['treatments']:
        name=treatment['name'];captured=[]
        def capture(*args,**kwargs):
            captured.append(np.asarray(args[0] if args else kwargs['head_embedding']).copy())
            return original(*args,**kwargs)
        kwargs=dict(n_components=2,n_neighbors=16,metric='cosine',min_dist=.1,spread=1.,
            negative_sample_rate=5,random_state=42,transform_seed=42,n_epochs=30,
            init=initial.copy(),n_jobs=4,low_memory=True,precomputed_knn=(indices,distances,None),verbose=False)
        if treatment['window'] is not None:kwargs['negative_selection_range']=treatment['window']
        impl.optimize_layout_euclidean=capture
        try: value=np.asarray(umap.UMAP(**kwargs).fit_transform(x),np.float32)
        finally:impl.optimize_layout_euclidean=original
        assert len(captured)==1 and np.isfinite(value).all()
        outputs[name]=value;starts[name]=captured[0]
        cp=folder/(name+'.npy');np.save(cp,value)
        ip=folder/(name+'-initial.npy');np.save(ip,captured[0])
        records.append(dict(treatment=treatment,coordinates=bind(cp),optimizer_initialization=bind(ip)))
    np.testing.assert_array_equal(outputs['implicit_default'],outputs['explicit_default'])
    for value in starts.values():np.testing.assert_array_equal(value,starts['implicit_default'])
    assert not np.array_equal(outputs['implicit_default'],outputs['fraction01'])
    immutable(OUT,dict(status='passed',registration=bind(REG),outputs=records,
        implicit_explicit_default_bitwise_equal=True,all_optimizer_initializations_bitwise_equal=True,
        fractional_window_changes_coordinates=True,source=bind(__file__),runner=reg['runner'],
        actual_implementation=bind(impl.__file__),actual_layouts=bind(layouts.__file__),
        completed_utc=now()))
    print('UMAP explicit-window and initialization controls passed.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
