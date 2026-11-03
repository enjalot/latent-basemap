"""Replay captured optimizer inputs for common-prefix and short-schedule fits."""
from .common import *
from .jobs import enqueue,spec
from . import umap_input_capture as capture,umap_work_plan as work,umap_fit
import copy
import sys
import time
import numpy as np

REG=ROOT/'registrations/umap-work-execution-v1.json'
QUAL=ROOT/'reports/umap-work-input-reconstruction-v1.json'
BASE=ROOT/'fits/umap-work-v1'


def reconstruct(inputs,graph):
    from umap.umap_ import make_epochs_per_sample
    initial=np.array(np.load(checked(inputs['initial'])),dtype=np.float32,order='C',copy=True)
    arrays=dict(head_embedding=initial,tail_embedding=initial,csr_indptr=graph.indptr,
        csr_indices=graph.indices,csr_data=graph.data,
        epochs_per_sample=make_epochs_per_sample(graph.data,200),rng_state=np.load(checked(inputs['rng_state'])).copy())
    def decode(value,key=None):
        if isinstance(value,dict) and value.get('kind')=='array_fingerprint':
            result=arrays[key];assert capture.encode(result)==value,(key,'reconstructed array differs');return result
        if isinstance(value,dict) and value.get('kind')=='numpy_random_state':
            rng=np.random.RandomState();rng.set_state((value['algorithm'],np.asarray(value['keys'],np.uint32),
                value['position'],value['has_gaussian'],value['cached_gaussian']))
            assert capture.encode(rng)==value;return rng
        if isinstance(value,dict):return {k:decode(v,k) for k,v in value.items()}
        if isinstance(value,list):return [decode(v) for v in value]
        return value
    arguments={k:decode(v,k) for k,v in inputs['arguments'].items()}
    assert arguments['head_embedding'] is arguments['tail_embedding']
    assert capture.encode(arguments)==inputs['arguments']
    assert arguments['optimizer']=='adam' and arguments['n_epochs']==200 and not arguments['densmap']
    return arguments


def register():
    plan=read(work.PLAN);assert plan['status']=='passed';science=read(work.REG);cells=[]
    for condition in plan['conditions']:
        c=next(c for c in science['conditions'] if c['dataset']==condition['dataset']);base=c['baseline']
        for treatment in ['prefix','short']:
            name=base['id']+'-'+treatment+str(condition['selected_epochs'])
            value=copy.deepcopy(read(checked(base['fit_spec'])))
            value.update(dataset=name,output_dir=str(BASE/name),schema='umap-captured-optimizer-control-v1',
                n_epochs=200 if treatment=='prefix' else condition['selected_epochs'],
                optimizer_control=dict(treatment=treatment,selected_epochs=condition['selected_epochs'],
                    common_graph_and_intervals_from_epochs=200,source_fit=base['output'],
                    input_capture_receipt=str(capture.BASE/base['id']/'receipt.json'),event_plan=bind(work.PLAN)))
            path=ROOT/'specs'/(name+'.fit.json');immutable(path,value)
            cells.append(dict(id=name,dataset=condition['dataset'],support=4000000,window=400000,
                treatment=treatment,epochs=condition['selected_epochs'],baseline=base,
                fit_spec=bind(path),fit=str(BASE/name/'receipt.json'),event_plan=condition))
    runtime=read(checked(read(capture.REG)['runtime_template']))
    immutable(REG,dict(status='registered',source=bind(__file__),science=bind(work.REG),event_plan=bind(work.PLAN),
        schedule_qualification=bind(work.QUAL),input_capture=bind(capture.REG),cells=cells,
        reconstruction='Load the retained pruned CSR graph and captured initialization/RNG. Recompute200-epoch edge intervals. Require exact dtype, shape and content hash for every original optimizer argument, including the same shared head/tail array object.',
        prefix_validation='The native epoch-list call must end bitwise equal to its original full200-epoch fitted map before accepting its101-epoch prefix.',
        timing='Prefix replay executes200epochs and saves the101-epoch model; charge the full invocation, record scientific101-epoch exposure separately. It is not a compute-saving or resume claim. Short fits execute101epochs.',registered_utc=now()))
    job=spec('umap-work-input-reconstruction-v1',MODULE+'.umap_work_fit',['qualify'],threads=4,memory=6,
        seconds=600,disk=.02,python=runtime['base_python'],outputs=[QUAL])
    job['env']={'PYTHONPATH':runtime['overlay_path']+os.pathsep+str(REPO),'LD_LIBRARY_PATH':runtime['mkl_library_directory']}
    enqueue(job,dependencies=[{**bind(REG),'status':'registered'}])
    for c in cells:
        runtime=read(checked(c['baseline']['runtime']))
        job=spec('umap-work-'+c['id'],MODULE+'.umap_work_fit',['fit',c['id']],threads=4,memory=16,
            seconds=10000 if c['treatment']=='prefix' else 6000,disk=.1,fit=True,python=runtime['base_python'],outputs=[c['fit']])
        job['env']={'PYTHONPATH':runtime['overlay_path']+os.pathsep+str(REPO),'LD_LIBRARY_PATH':runtime['mkl_library_directory']}
        enqueue(job,dependencies=[{**bind(REG),'status':'registered'},dict(path=str(QUAL),status='passed'),
            dict(path=str(capture.BASE/c['baseline']['id']/'receipt.json'),status='complete')])
    print('Queued four UMAP common-input work controls at101epochs',flush=True)


def qualify():
    import umap.layouts as layouts
    from umap.umap_ import make_epochs_per_sample
    from scipy.sparse import csr_matrix,save_npz,load_npz
    import numba
    numba.set_num_threads(4);r=read(REG);assert r['source']==bind(__file__)
    n=1536;rows=np.repeat(np.arange(n),3);cols=np.column_stack([(np.arange(n)+k)%n for k in [1,7,29]]).ravel()
    graph=csr_matrix((np.tile(np.array([1.,.5,.25],np.float32),n),(rows,cols)),shape=(n,n))
    initial=np.random.default_rng(20261026).normal(size=(n,2)).astype(np.float32)
    folder=ROOT/'qualification/umap-work-reconstruction-v1';folder.mkdir(parents=True,exist_ok=False)
    gp=folder/'graph.npz';save_npz(gp,graph,compressed=False);records=[]
    call=capture.observer(layouts.optimize_layout_euclidean,folder/'capture',records)
    before=initial.copy()
    result=call(head_embedding=initial,tail_embedding=initial,head=None,tail=None,n_epochs=200,n_vertices=n,
        epochs_per_sample=make_epochs_per_sample(graph.data,200),a=1.5769434602697652,b=.8950608778515733,
        rng_state=np.array([1791095845,-12091157,946286476],np.int64),negative_sample_rate=5,
        csr_indptr=graph.indptr,csr_indices=graph.indices,csr_data=graph.data,optimizer='adam',
        random_state=np.random.RandomState(42),negative_selection_range=153,verbose=False)
    rebuilt=reconstruct(records[0],load_npz(gp));np.testing.assert_array_equal(rebuilt['head_embedding'],before)
    replay=layouts.optimize_layout_euclidean(**rebuilt);np.testing.assert_array_equal(replay,result)
    immutable(QUAL,dict(status='passed',registration=bind(REG),source=bind(__file__),
        reconstructed_all_argument_fingerprints_exact=True,head_tail_alias_preserved=True,
        reconstructed_optimizer_endpoint_bitwise_equal=True,fixture_rows=n,fixture_epochs=200,
        inputs=bind(folder/'capture/inputs.json'),graph=bind(gp),completed_utc=now()))
    print('Exact UMAP optimizer-input reconstruction qualified',flush=True)


def fit(key):
    import numba
    import umap.layouts as layouts
    from scipy.sparse import load_npz
    from experiments.benchmark_20261019.methods import umap_source_identity
    started=time.monotonic();r=read(REG);q=read(QUAL)
    assert r['source']==q['source']==bind(__file__) and q['status']=='passed' and q['registration']==bind(REG)
    checked(r['science']);checked(r['event_plan']);checked(r['schedule_qualification']);checked(r['input_capture'])
    c=next(v for v in r['cells'] if v['id']==key);value=read(checked(c['fit_spec']));base=c['baseline']
    parent=read(base['output']);assert parent['status']=='complete' and parent['umap_source_identity']==umap_source_identity()
    observed_path=capture.BASE/base['id']/'receipt.json';observed=read(observed_path)
    assert observed['status']=='complete' and observed['fit']==bind(base['output'])
    inputs=read(checked(observed['inputs']));graph_binding={k:parent['fit_state'][k] for k in ['path','sha256']}
    graph=load_npz(checked(graph_binding));assert graph.shape==(4000000,4000000)
    # The event-only plan used the accepted historical graph. A different graph
    # must not inherit its nominal matching claim.
    planned=load_npz(checked(c['event_plan']['graph']))
    for a,b in [(graph.indptr,planned.indptr),(graph.indices,planned.indices),(graph.data,planned.data)]:np.testing.assert_array_equal(a,b)
    del planned
    arguments=reconstruct(inputs,graph);assert arguments['negative_selection_range']==400000
    numba.set_num_threads(4);folder=BASE/key;folder.mkdir(parents=True,exist_ok=False)
    args=dict(arguments,n_epochs=[c['epochs']-1,200] if c['treatment']=='prefix' else c['epochs'])
    begin=time.monotonic();result=layouts.optimize_layout_euclidean(**args);fit_seconds=time.monotonic()-begin
    endpoint_replay=False
    if c['treatment']=='prefix':
        assert len(result)==2
        expected=np.load(parent['coordinates']['train']['path'],mmap_mode='r')
        assert sha(parent['coordinates']['train']['path'])==parent['coordinates']['train']['sha256']
        np.testing.assert_array_equal(result[-1],expected);coordinates=result[0];endpoint_replay=True
    else:coordinates=result
    assert coordinates.shape==(4000000,2) and coordinates.dtype==np.float32 and np.isfinite(coordinates).all()
    cp=folder/'train.npy';np.save(cp,coordinates)
    parameters=copy.deepcopy(parent['parameters']);parameters['n_epochs']=value['n_epochs']
    inherited={k:parent[k] for k in ['training_size','method','role_manifest_id','role_manifest_sha256','source_manifest_id',
        'role_contract','role_identity','graph_identity','graph_receipt_path','graph_receipt_sha256','graph_adapter',
        'input_artifacts','fit_state','umap_source_identity']}
    immutable(folder/'receipt.json',dict(status='complete',schema='umap-captured-optimizer-fit-v1',registration=bind(REG),
        source=bind(__file__),dataset=key,config_path=c['fit_spec']['path'],config_sha256=umap_fit._sha_json(value),
        parameters=parameters,coordinates=dict(train=dict(**bind(cp),shape=[4000000,2],dtype='float32',bytes=cp.stat().st_size)),
        **inherited,original_fit=bind(base['output']),optimizer_input_capture=bind(observed_path),
        all_original_optimizer_inputs_reconstructed_exactly=True,full200_endpoint_replayed_bitwise=endpoint_replay,
        treatment=c['treatment'],model_completed_epochs=c['epochs'],optimizer_schedule_horizon=value['n_epochs'],
        scientific_model_events=c['event_plan']['selected_4m_events'],
        invocation_executed_epochs=200 if c['treatment']=='prefix' else c['epochs'],
        invocation_event_totals=c['event_plan']['full4m200_events'] if c['treatment']=='prefix' else c['event_plan']['selected_4m_events'],
        relative_event_residual_to_2m=c['event_plan']['relative_event_residual'],fit_seconds=fit_seconds,
        timing_scope=r['timing'],projection_roles={},insertion_batch_permutation_qualification=None,
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    print('UMAP work control complete',key,fit_seconds,flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
