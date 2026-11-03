"""Original P2 R1 fresh 512+4096 paired cost pilot after reviewed transfer.

This task measures a complete training path. Its states are never production
initializers and no development or confirmation outcome is read.
"""
from pathlib import Path
import gc, hashlib, math, signal, sys, time, traceback
from .durable_common import bind, checked, read, write


def load(spec,np,torch):
    from .p2r1_native_events_v1 import RootLaw
    prepared=read(spec['preparation_result'])['result'];source=read(spec['graph_result'])['result']
    if not prepared['exact_event_fields_and_accepted_counters']:raise ValueError('Original native event parity required')
    arrays={k:np.load(checked(v),allow_pickle=False) for k,v in source['arrays'].items()}
    law=RootLaw(*(arrays[k] for k in ('ids','a','b','weights')),identity=source['identity'],native_library=checked(prepared['native_library']))
    if law.bindings!=source['law_bindings']:raise AssertionError('Original source law changed')
    device=torch.device('cuda:0');free,total=torch.cuda.mem_get_info(device);torch.cuda.set_per_process_memory_fraction(min(22*1024**3,.8*free)/total,device)
    begin=time.monotonic();canonical=np.load(checked(prepared['canonical_cache']),allow_pickle=False,mmap_mode='r');resident=torch.empty((len(law.ids),768),device=device,dtype=torch.float32);digest=hashlib.sha256()
    for first in range(0,len(law.ids),20000):
        values=np.array(canonical[arrays['role_order'][first:first+20000]],copy=True);digest.update(values.tobytes());resident[first:first+len(values)].copy_(torch.from_numpy(values).to(device))
    canonical._mmap.close();torch.cuda.synchronize()
    if digest.hexdigest()!=prepared['canonical_stream_sha256']:raise AssertionError('Complete canonical bytes changed')
    anchor=np.load(checked(prepared['anchor_canonical_input']),allow_pickle=False);positions=np.load(checked(prepared['selections']['anchor-initialization']['positions']),allow_pickle=False)
    if not np.array_equal(resident[torch.as_tensor(positions,device=device)].cpu().numpy(),anchor):raise AssertionError('Source/anchor gather changed')
    class Reader:
        def __len__(self):return len(resident)
        def __getitem__(self,indices):return resident[torch.from_numpy(np.array(indices,dtype=np.int64,copy=True)).to(device)]
    return prepared,arrays,law,resident,Reader(),torch.from_numpy(anchor),dict(load_and_hash_seconds=time.monotonic()-begin,available_device_bytes=free,source_tensor_bytes=resident.numel()*resident.element_size(),canonical_stream_sha256=digest.hexdigest())


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic();stop=[False];signal.signal(signal.SIGTERM,lambda *args:stop.__setitem__(0,True))
    try:
        np,torch,guard=environment(spec)
        from .p2r1_training_v2 import PairedRoot,exact
        from .p2r1_components_v1 import batch_checks
        from .owner_p3_serving_v1 import tensor_digest
        from .owner_r4_assets_v1 import save_array
        from .p4_training_v5 import atomic_torch_save
        selected=read(checked(spec['previous_cost']))['result']['selected_slice']
        if selected!=8192 or spec['warmup_updates']!=512 or spec['timed_updates']!=4096:raise ValueError('Only registered complete original pilot allowed')
        prepared,arrays,law,resident,reader,anchor,loading=load(spec,np,torch);identity=dict(scientific=spec['scientific'],source=bind(spec['preparation_result']),engine=spec['sources']['p2r1_training_v2'],purpose='Fresh512plus4096costonly;productioninitializationforbidden')
        engine=PairedRoot(law,reader,device='cuda:0',slice_size=selected,identity=identity,anchor_inputs=anchor)
        for arm in ('A','B'):
            if tensor_digest(engine.roots[arm].state_dict())!=prepared['initializers'][arm]['tensor_state_sha256']:raise AssertionError('Fresh registered initializer changed')
        records=[];checkpoint_seconds=[];resume={};torch.cuda.reset_peak_memory_stats()
        def checkpoint(label):
            begin=time.monotonic();p=out/'retained'/(label+'.pt');atomic_torch_save(p,engine.state_dict());checkpoint_seconds.append(time.monotonic()-begin);return bind(p)
        for update in range(4608):
            if stop[0] or time.monotonic()-started>spec['seconds']-35:
                ck=checkpoint('bounded-last');write(out/'result.json',dict(status='complete',result=dict(complete_qualification=False,successful_paired_updates=engine.accepted_steps,checkpoint=ck,scientific=spec['scientific'],scope='Incomplete cost qualification, not a scientific rejection or production initializer.'),elapsed_seconds=time.monotonic()-started));return
            begin=time.monotonic();record=engine.step(witness=update in (0,31,511,2559,4607));record['outer_complete_step_seconds']=time.monotonic()-begin;records.append(record)
            if update==31:checkpoint('restart-probe-u32')
            if update==32:
                saved=torch.load(out/'retained/restart-probe-u32.pt',map_location='cpu',weights_only=False);expected=engine.state_dict();restored=PairedRoot(law,reader,device='cuda:0',slice_size=selected,identity=identity,anchor_inputs=anchor);restored.restore(saved);observation=restored.step(witness=False);exact(restored.state_dict(),expected,'P2original chosen-slice persisted32to33');resume=dict(exact_models_optimizer_rng_stream_tape=True,event_equal=observation['event_sha256']==record['event_sha256'])
                if not all(resume.values()):raise AssertionError('Persisted chosen-slice event changed')
                del restored,saved,expected;gc.collect()
            if (update+1)%512==0:checkpoint('latest')
            if (update+1)%128==0:write(out/'progress.json',dict(successful_paired_updates=engine.accepted_steps,required=4608,elapsed_seconds=time.monotonic()-started,latest_step_seconds=records[-1]['outer_complete_step_seconds']))
        final=checkpoint('paired-u4608');exports={};timings={};warm={}
        def canonical(root,x):
            yy=[];pp=[]
            with torch.no_grad(),batch_checks():
                for first in range(0,len(x),4096):
                    n=min(4096,len(x)-first);padded=torch.zeros((4096,768),device='cuda:0');padded[:n]=x[first:first+n];y,p,_,_=root(padded);yy.append(y[:n].cpu().numpy());pp.append(p[:n].cpu().numpy())
            return np.concatenate(yy),np.concatenate(pp)
        for arm,root in engine.roots.items():
            root.eval();begin=time.monotonic();y,p=canonical(root,resident[:65536]);timings[arm]=time.monotonic()-begin;exports[arm]=dict(overview=save_array(out/'retained'/(arm+'-training65536-overview.npy'),y),code=save_array(out/'retained'/(arm+'-training65536-code.npy'),p))
            warm[arm]={}
            for count in (1,32,256,1024):
                observations=[]
                for repeat in range(5):
                    torch.cuda.synchronize();begin=time.monotonic();yy,pp=canonical(root,resident[:count]);observations.append(time.monotonic()-begin)
                warm[arm][str(count)]=observations
            del y,p;gc.collect()
        steady=records[512:];windows=[steady[:2048],steady[2048:]];window_means=[math.fsum(v['outer_complete_step_seconds'] for v in w)/len(w) for w in windows];rate=max(window_means)
        write(out/'retained/steps.json',records)
        write(out/'result.json',dict(status='complete',result=dict(complete_qualification=True,successful_paired_updates=4608,warmup_updates=512,timed_updates=4096,selected_slice=selected,steady2048_window_mean_pair_seconds=window_means,conservative_pair_seconds=rate,variable_GPU_seconds_with_1p25_headroom={str(n):1.25*n*rate for n in (81920,163840)},loading=loading,checkpoint=final,checkpoint_seconds=checkpoint_seconds,steps=bind(out/'retained/steps.json'),resume_32_to_33=resume,exports=exports,canonical65536_export_seconds=timings,warm_canonical_projection_seconds=warm,warm_projection_scope='Already canonical GPU-resident source through fixed4096 padded model to host3D/code32. Raw source transformation and fresh-process launch/load are separate costs.',peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),replay_attempts=engine.replay_attempts,scientific=spec['scientific'],original_cost=spec['previous_cost'],transfer=spec['resource_transfer'],production_authorized=False,scope='Original fresh paired512warmup+4096timed cost-only qualification at previously cost-selected8192slice. Complete source hash, both arms, exact events/optimizers, disk restart and exports measured. Every pilot weight is discarded; no geometry quality is inspected or endpoint chosen here.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
