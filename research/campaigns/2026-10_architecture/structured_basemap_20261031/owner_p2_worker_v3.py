"""P2 original graph preparation and bounded measured slice selection."""
from pathlib import Path
import gc
import hashlib
import json
import sys
import time
import traceback
from .durable_common import bind,checked,read,write


def graph(spec,out,np,torch):
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    from . import p2_source_assets_v2 as assets
    from .owner_r4_assets_v1 import save_array
    scientific=read(checked(spec['scientific']));source=Source('openalex');guard,_=clamp_known_import_effects()
    try:
        reader,law,producer=assets.prepare(source,scientific['source_identity'],out/'scratch/original-graph')
        arrays={k:save_array(out/'retained'/(k+'.npy'),v) for k,v in dict(ids=law.ids,a=law.a,b=law.b,weights=law.weights,role_order=reader.order).items()}
        return dict(arrays=arrays,producer=bind(out/'scratch/original-graph/complete.json'),identity=scientific['source_identity'],law_bindings=law.bindings,
            scope='Every original weighted directed edge retained; only exact stable-ID role/edge permutation. No P1 filtering.')
    finally:source.close()


def cost(spec,out,np,torch):
    from .p2_events_v3 import qualify_domain
    from .p2_events_v5 import RootLaw,qualify_gpu_diagnostics
    from .p2_training_v4 import PairedRoot,SLICE_LADDER,clone_tree
    from .p2_training_qualification_v5 import qualify
    from .p4_training_v5 import atomic_torch_save
    from .owner_r4_assets_v1 import save_array
    scientific=read(checked(spec['scientific']));prepared=read(spec['graph_result'])['result'];cached=read(spec['source_cache_result'])['result']
    if prepared['identity']!=scientific['source_identity']:raise ValueError('Different P2 source law')
    cache_scientific=read(checked(read(spec['source_cache_result'])['scientific_registration']))
    if cache_scientific['p1_source_identity']!=scientific['source_identity']:raise ValueError('Reused canonical cache source differs')
    if cached['roles']['train_A_1000000']['parent']!=read(checked(scientific['source_identity']['roles']))['records']['train_A_1000000']:
        raise ValueError('Reused ordered training role differs')
    a={k:np.load(checked(v),allow_pickle=False) for k,v in prepared['arrays'].items()}
    native_result=read(checked(spec['native_events_result']))['result']
    if not native_result['all_event_fields_bitwise'] or not native_result['committed_exposure_and_tape_exact']:raise ValueError('Original event equivalence is incomplete')
    law=RootLaw(a['ids'],a['a'],a['b'],a['weights'],identity=prepared['identity'],native_library=checked(native_result['library']))
    if law.bindings!=prepared['law_bindings']:raise ValueError('Reloaded original law differs')
    canonical=np.load(checked(cached['canonical']['train_A_1000000']),mmap_mode='r',allow_pickle=False)
    role_order=a['role_order'];ids=np.load(checked(cached['roles']['train_A_1000000']['ids']),allow_pickle=False)
    if not np.array_equal(ids[role_order],law.ids):raise ValueError('Canonical source permutation differs')
    if cached['canonical']['train_A_1000000']['canonical_bytes_sha256']!=read(checked(prepared['producer']))['normalized_graph_input_sha256']:
        raise ValueError('Exact original graph input digest differs')
    class Reader:
        def __init__(self):self.rows_read=0;self.gather_seconds=0.
        def __len__(self):return len(role_order)
        def __getitem__(self,indices):
            begun=time.monotonic();value=np.array(canonical[role_order[indices]],dtype=np.float32,order='C',copy=True)
            self.gather_seconds+=time.monotonic()-begun;self.rows_read+=len(indices);return value
    reader=Reader();digest=hashlib.sha256();hash_started=time.monotonic()
    for first in range(0,len(reader),20000):digest.update(reader[np.arange(first,min(first+20000,len(reader)),dtype=np.int64)].tobytes())
    write(out/'retained/canonical-reader.json',dict(rows=len(reader),shape=[len(reader),768],dtype='float32',sha256=digest.hexdigest(),
        source_cache=cached['canonical']['train_A_1000000'],stable_id_permutation=prepared['arrays']['role_order'],elapsed_seconds=time.monotonic()-hash_started,
        scope='Complete newly emitted stable-ID reader payload hashed before any pilot update; original role cache separately authenticated.'))
    device=torch.device('cuda:0')
    free,total=torch.cuda.mem_get_info(device)
    if 24*1024**3>.8*free:raise RuntimeError('Registered24GiB device reservation exceeds80percent of available memory')
    torch.cuda.set_per_process_memory_fraction(22*1024**3/total,device)
    domain=qualify_domain();write(out/'retained/cdf-domain-fixture.json',domain)
    gpu_events=qualify_gpu_diagnostics(law,device);write(out/'retained/gpu-integer-membership.json',gpu_events)
    native=qualify(device)
    write(out/'retained/repaired-transaction.json',native)
    identity=dict(scientific=spec['scientific'],scoring=spec['scoring'],source_law=prepared['producer'],implementation=spec['sources'],
        canonical_input=cached['canonical']['train_A_1000000'],purpose='Cost-only fresh pilots; no production continuation or quality-based selection.')
    rungs=[]
    try:
        for size in SLICE_LADDER:
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();begun=time.monotonic();engine=None
            record=dict(slice_size=size,status='running',steps=[]);rungs.append(record);directory=out/'retained'/f'slice-{size}';directory.mkdir()
            try:
                engine=PairedRoot(law,reader,device=device,slice_size=size,identity=identity)
                for index in range(32):
                    record['steps'].append(engine.step(witness=index in (0,15,31)))
                    write(out/'progress.json',dict(rungs=rungs))
                saved=engine.state_dict();atomic_torch_save(directory/'paired-checkpoint.pt',saved)
                coordinates={}
                x=torch.from_numpy(reader[np.arange(32,dtype=np.int64)]).to(device)
                for arm,model in engine.roots.items():
                    model.eval();atomic_torch_save(directory/(arm+'-model.pt'),dict(arm=arm,successful_updates=32,model=clone_tree(model.state_dict()),identity=identity))
                    with torch.no_grad():y,z,_,_=model(x)
                    coordinates[arm]=dict(overview=save_array(directory/(arm+'-overview.npy'),y.cpu().numpy()),code=save_array(directory/(arm+'-code.npy'),z.cpu().numpy()))
                record.update(status='complete',successful_paired_updates=32,checkpoint=bind(directory/'paired-checkpoint.pt'),coordinates=coordinates,
                    mean_complete_pair_seconds=sum(v['full_step_seconds'] for v in record['steps'])/32,
                    two16_update_windows_seconds=[sum(v['full_step_seconds'] for v in record['steps'][i:i+16]) for i in (0,16)])
                del saved,x
            except torch.cuda.OutOfMemoryError as exc:
                record.update(status='slice_exceeds_memory',reason=str(exc),scope='This accumulation slice only, not a scientific rejection.')
            finally:
                record.update(elapsed_seconds=time.monotonic()-begun,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                if engine is not None:del engine
                gc.collect();torch.cuda.empty_cache();write(out/'progress.json',dict(rungs=rungs))
        valid=[v for v in rungs if v['status']=='complete']
        if not valid:raise RuntimeError('No slice completed; implementation/resource diagnosis required')
        selected=min(valid,key=lambda v:(v['mean_complete_pair_seconds'],v['slice_size']))
        return dict(rungs=rungs,selected_slice=selected['slice_size'],mean_complete_pair_seconds=selected['mean_complete_pair_seconds'],
            optimistic_variable_fit_seconds={str(u):1.25*u*selected['mean_complete_pair_seconds'] for u in (81920,163840)},
            source_rows_gathered=reader.rows_read,source_gather_seconds=reader.gather_seconds,
            native=bind(out/'retained/repaired-transaction.json'),scope='Measured cost-only ladder; full production admission is a separate pre-outcome forecast, not a quality decision.')
    finally:canonical._mmap.close()


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=globals()[spec['operation']](spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun));raise

if __name__=='__main__':main(sys.argv[1])
