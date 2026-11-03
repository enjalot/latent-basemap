"""Observe exact optimizer inputs without changing the queued UMAP fits."""
from .common import *
from .jobs import enqueue,spec
from . import umap_runtime,umap_fit
import functools
import inspect
import sys
import time
import copy
import numpy as np

REG=ROOT/'registrations/umap-optimizer-input-capture-v1.json'
QUAL=ROOT/'reports/umap-optimizer-input-capture-qualification-v1.json'
BASE=ROOT/'data/umap-optimizer-inputs-v1'
PARENT=ROOT/'registrations/umap-window-factorial-v1.json'


def encode(value):
    if isinstance(value,np.ndarray):
        a=np.ascontiguousarray(value)
        return dict(kind='array_fingerprint',shape=list(a.shape),dtype=str(a.dtype),
            content_sha256=hashlib.sha256(memoryview(a).cast('B')).hexdigest())
    if isinstance(value,np.random.RandomState):
        state=value.get_state()
        return dict(kind='numpy_random_state',algorithm=state[0],keys=state[1].tolist(),
            position=int(state[2]),has_gaussian=int(state[3]),cached_gaussian=float(state[4]))
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:encode(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [encode(v) for v in value]
    assert value is None or isinstance(value,(str,int,float,bool)),type(value)
    return value


def observer(original,folder,records):
    @functools.wraps(original)
    def wrapped(*args,**kwargs):
        begin=time.monotonic();bound=inspect.signature(original).bind(*args,**kwargs);bound.apply_defaults();values=bound.arguments
        assert not records,'Expected one fitted optimizer call'
        assert values['optimizer']=='adam' and values['n_epochs']==200 and not values['densmap']
        assert values['head_embedding'] is values['tail_embedding']
        # Array fingerprints preserve large graph identity without duplicating
        # its already retained CSR storage. Save only initialization and RNG.
        encoded={k:encode(v) for k,v in values.items()}
        folder.mkdir(parents=True,exist_ok=False);path=folder/'initial.npy'
        np.save(path,values['head_embedding'])
        rng=values['rng_state'].copy();np.save(folder/'rng_state.npy',rng)
        input_record=dict(arguments=encoded,initial=bind(path),rng_state=bind(folder/'rng_state.npy'),
            shared_head_tail_object=True,observation_seconds=time.monotonic()-begin)
        immutable(folder/'inputs.json',input_record);records.append(input_record)
        return original(*args,**kwargs)
    return wrapped


def register():
    parent=read(PARENT);pilot=read(ROOT/'registrations/umap-window-control-pilot-v1.json')
    runtime=read(checked(pilot['runtime']));conditions=parent['conditions']
    for c in conditions:
        folder=ROOT/'jobs'/c['id']
        assert not (folder/'receipt.json').exists()
        if (folder/'state.json').exists():assert read(folder/'state.json')['status']=='deferred'
        assert not Path(c['output']).exists()
    immutable(REG,dict(status='registered',source=bind(__file__),parent=bind(PARENT),
        runtime_wrapper=bind(umap_runtime.__file__),fit_runner=bind(umap_fit.__file__),conditions=conditions,
        runtime_template=pilot['runtime'],
        intervention='Observation only. Wrap the optimizer entrypoint, fingerprint arguments and save exact initialized coordinates plus NumPy/compiled RNG states, then invoke the original function with the original objects and arguments.',
        purpose='Enable later common-graph, common-initialization and schedule-prefix work controls. This registration adds no numerical treatment or quality comparison.',
        qualification='At200epochs on a1536-row precomputed synthetic graph, compare an ordinary UMAP fit with the observed fit from the identical initialization and RNG. Require bitwise endpoint equality and identical optimizer input witnesses.',
        costs='Capture and hashing overhead is recorded separately and remains included in the reported fit/job wall time; no silent timing subtraction.',registered_utc=now()))
    job=spec('umap-optimizer-input-capture-qualification-v1',MODULE+'.umap_input_capture',['qualify'],
        threads=4,memory=6,seconds=600,disk=.02,python=runtime['base_python'],outputs=[QUAL])
    job['env']={'PYTHONPATH':runtime['overlay_path']+os.pathsep+str(REPO),'LD_LIBRARY_PATH':runtime['mkl_library_directory']}
    enqueue(job,dependencies=[{**bind(REG),'status':'registered'}])
    for c in conditions:
        path=ROOT/'queue'/(c['id']+'.json');item=read(path);old=read(checked(item['spec']))
        replacement=dict(old,id='umap-observed-'+c['id'],argv=[old['argv'][0],'-m',MODULE+'.umap_input_capture','fit',c['id']],
            expected_outputs=[c['output'],str(BASE/c['id']/'receipt.json')],disk_gib=old['disk_gib']+.05)
        path.rename(ROOT/'queue-cancelled'/path.name)
        enqueue(replacement,dependencies=[*item['dependencies'],{**bind(REG),'status':'registered'},dict(path=str(QUAL),status='passed')])
    print('Added qualified optimizer-input observation to four unstarted UMAP fits',flush=True)


def qualify():
    import umap
    import umap.umap_ as module
    import numba
    from scipy.spatial.distance import cdist
    r=read(REG);assert r['source']==bind(__file__);numba.set_num_threads(4)
    rng=np.random.default_rng(20261026);x=rng.normal(size=(1536,16)).astype(np.float32)
    x/=np.linalg.norm(x,axis=1,keepdims=True);d=cdist(x,x,metric='cosine');np.fill_diagonal(d,-1)
    nearest=np.argsort(d,axis=1,kind='stable')[:,:16].astype(np.int32)
    distances=np.maximum(np.take_along_axis(d,nearest,axis=1),0).astype(np.float32)
    init=rng.normal(scale=1e-4,size=(len(x),2)).astype(np.float32)
    original=module.optimize_layout_euclidean;values={};witnesses=[];records=[]
    kwargs=dict(n_components=2,n_neighbors=16,metric='cosine',min_dist=.1,spread=1.,negative_sample_rate=5,
        random_state=42,transform_seed=42,n_epochs=200,n_jobs=4,low_memory=True,
        precomputed_knn=(nearest,distances,None),negative_selection_range=153,verbose=False)
    for name in ['plain','observed']:
        def witness(*args,**kw):
            bound=inspect.signature(original).bind(*args,**kw);bound.apply_defaults()
            witnesses.append({k:encode(v) for k,v in bound.arguments.items()})
            return original(*args,**kw)
        module.optimize_layout_euclidean=witness if name=='plain' else observer(original,ROOT/'qualification/umap-input-capture-v1',records)
        try:values[name]=umap.UMAP(**kwargs,init=init.copy()).fit_transform(x.copy())
        finally:module.optimize_layout_euclidean=original
    np.testing.assert_array_equal(values['plain'],values['observed'])
    assert witnesses[0]==records[0]['arguments']
    immutable(QUAL,dict(status='passed',registration=bind(REG),source=bind(__file__),
        exact_optimizer_arguments_replayed=True,endpoint_bitwise_equal=True,
        fixture=dict(rows=1536,source_dimensions=16,epochs=200,window=153,optimizer='adam'),
        inputs=bind(ROOT/'qualification/umap-input-capture-v1/inputs.json'),completed_utc=now()))
    print('Optimizer-input observer is numerically invisible',flush=True)


def fit(key):
    r=read(REG);q=read(QUAL)
    assert r['source']==q['source']==bind(__file__) and q['status']=='passed' and q['registration']==bind(REG)
    assert r['runtime_wrapper']==bind(umap_runtime.__file__) and r['fit_runner']==bind(umap_fit.__file__)
    c=next(v for v in r['conditions'] if v['id']==key)
    checked(c['runtime']);checked(c['fit_spec'])
    import umap.umap_ as module
    original=module.optimize_layout_euclidean;records=[]
    module.optimize_layout_euclidean=observer(original,BASE/key,records)
    sys.argv=[umap_runtime.__file__,'--contract',c['runtime']['path'],c['fit_spec']['path']]
    try:code=umap_runtime.main()
    finally:module.optimize_layout_euclidean=original
    assert code==0 and len(records)==1
    f=read(c['output']);assert f['status']=='complete'
    witness=f['initialization_witnesses'][0];np.testing.assert_array_equal(np.load(witness['path']),np.load(records[0]['initial']['path']))
    immutable(BASE/key/'receipt.json',dict(status='complete',registration=bind(REG),source=bind(__file__),
        fit=bind(c['output']),inputs=bind(BASE/key/'inputs.json'),initialization_matches_fit_witness=True,
        observation_seconds=records[0]['observation_seconds'],original_optimizer_called_with_original_arguments=True,completed_utc=now()))
    print('UMAP fit and optimizer input capture complete',key,flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
