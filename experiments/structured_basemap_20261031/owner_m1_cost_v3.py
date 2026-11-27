"""Bounded native M1 qualification and complete three-arm training measurement."""
from pathlib import Path
import copy
import hashlib
import sys
import time
import traceback
from .durable_common import bind,checked,read,write


def qualify(spec,out,np,torch):
    from .m1_qualification_v1 import qualify as native
    from .owner_m1_events_v1 import philox,stage_key,alias_table,global_pack
    from .philox_events_v1 import philox4x32
    key=stage_key(read(checked(spec['scientific']))['source']['identity']['roles']['sha256'],'global')
    cases=[(u,s,r,c,a) for u,s,r,c,a in [(0,0,0,0,0),(0,1637,0,1,0),(0,14745,1,0,0),(161550,18,1,1,3)]]
    counters=torch.tensor([[u,s+r*(1<<31),0,c*(1<<20)+a] for u,s,r,c,a in cases],dtype=torch.int64)
    expected=philox4x32(counters,key).numpy();observed=np.asarray([philox(*case,*key) for case in cases],dtype=np.uint64)
    if not np.array_equal(expected,observed):raise AssertionError('M1 scalar/tensor Philox counter mismatch')
    weights=np.array([.1,.7,.4,.9],np.float32);threshold,alias,counts,audit=alias_table(weights)
    p=global_pack(0,np.array([0,1,2,3]),np.array([1,2,3,0]),threshold,alias,*key,rows=4)
    if np.any(p[0][1638:]==p[1][1638:]):raise AssertionError('M1 negative self exclusion failed')
    result=native(torch.device('cpu'));result['event_scalar_tensor_parity']=True;result['finite_alias_fixture']=audit
    return result


def cost(spec,out,np,torch):
    from . import m1_components_v1 as components,m1_geometry_batched_v1 as geometry
    from .m1_qualification_v1 import qualify as native
    from .owner_m1_events_v1 import global_pack,pack_digest
    from .p4_training_v5 import atomic_torch_save
    from .owner_r4_assets_v1 import save_array
    from .p2_training_v4 import clone_tree
    begun=time.monotonic();source=read(spec['source_result'])['result'];device=torch.device('cuda:0')
    from . import m1_qualification_v1 as fixture
    components.geometry=geometry;fixture.geometry=geometry
    native_result=native(device);write(out/'retained/native-cuda.json',native_result)
    def array(b,mmap=None):return np.load(checked(b),allow_pickle=False,mmap_mode=mmap)
    graph={k:array(v) for k,v in source['graph_arrays'].items()};threshold=array(source['alias']['threshold']);alias=array(source['alias']['alias']);key=tuple(source['stage_keys']['global']);ids=array(source['roles']['ids'])
    canonical=array(source['canonical_input'],'r');resident=torch.empty((1000000,768),device=device,dtype=torch.float32)
    for first in range(0,len(canonical),4096):resident[first:first+4096].copy_(torch.as_tensor(np.array(canonical[first:first+4096],copy=True),device=device))
    canonical._mmap.close();torch.cuda.synchronize()
    models={m.arm:m.to(device) for m in components.encoder_roster()}
    for name,model in models.items():model.load_state_dict(torch.load(checked(source['initializers'][name]),map_location=device,weights_only=False)['model'])
    opts={name:components.optimizer(m) for name,m in models.items()};scalers={name:torch.amp.GradScaler('cuda',init_scale=65536.,growth_factor=2.,backoff_factor=.5,growth_interval=2000) for name in models}
    edges={name:np.zeros(len(graph['weight']),np.uint32) for name in models};positive={name:np.zeros(1000000,np.uint64) for name in models};negative={name:np.zeros(1000000,np.uint64) for name in models}
    records=[];chains={name:'0'*64 for name in models};attempts={name:0 for name in models};skips={name:0 for name in models};exports={}
    fixed=resident[:32];timings={};accepted=0
    def save(update):
        t=time.monotonic()
        for name,model in models.items():
            folder=out/'retained'/name;folder.mkdir(exist_ok=True)
            model.eval()
            with torch.no_grad():coordinates=model(fixed,body_amp=False)
            payload=dict(model=clone_tree(model.state_dict()),optimizer=clone_tree(opts[name].state_dict()),amp=copy.deepcopy(scalers[name].state_dict()),
                successful_updates=update,attempts=attempts[name],skips=skips[name],event_chain=chains[name],next_event_update=update,
                scientific=spec['scientific'],source=bind(spec['source_result']),precision='body FP16AMP; post-body FP32; geometry/loss FP64; eval FP32',pilot=True)
            atomic_torch_save(folder/'restart.pt',payload)
            atomic_torch_save(folder/'model.pt',dict(model=payload['model'],successful_updates=update,scientific=spec['scientific'],pilot=True))
            exports[name]=dict(model=bind(folder/'model.pt'),restart=bind(folder/'restart.pt'),coordinates=save_array(folder/f'training32-root-u{update}.npy',coordinates[0].cpu().numpy()),hidden_e=save_array(folder/f'training32-e-u{update}.npy',coordinates[1].cpu().numpy()),hidden_v=save_array(folder/f'training32-v-u{update}.npy',coordinates[2].cpu().numpy()))
            model.train()
        torch.cuda.synchronize();timings[f'checkpoint_u{update}']=time.monotonic()-t
    save(0);setup=time.monotonic()-begun
    for update in range(64):
        before=time.monotonic();left,right,edge_rows,integer_attempts=global_pack(update,graph['left'],graph['right'],threshold,alias,*key)
        digest=pack_digest(update,left,right,ids,key);unique,inverse=np.unique(np.r_[left,right],return_inverse=True)
        x=resident[torch.as_tensor(unique,device=device)];a=torch.as_tensor(inverse[:16384],device=device);b=torch.as_tensor(inverse[16384:],device=device)
        labels=torch.cat((torch.ones(1638,device=device),torch.zeros(14746,device=device)));record=dict(update=update,unique_rows=len(unique),event_sha256=digest,arms={},event_gather_seconds=time.monotonic()-before)
        for name,model in models.items():
            t=time.monotonic();opt=opts[name];scaler=scalers[name]
            for retry in range(32):
                attempts[name]+=1;opt.zero_grad(set_to_none=True)
                for group in opt.param_groups:group['lr']=components.learning_rate(update,'global')
                with geometry.batch_checks():
                    overview,e,v,scalar,raw=model(x,body_amp=True)
                    loss,parts=geometry.global_loss(overview,e,v,scalar,name,a,b,labels)
                    scaler.scale(loss).backward()
                scaler.unscale_(opt)
                if any(p.grad is None for p in model.parameters()):raise FloatingPointError('Missing M1 gradient')
                valid=bool(torch.stack([torch.isfinite(p.grad).all() for p in model.parameters()]).all())
                scaler.step(opt);scaler.update()
                if valid:break
                skips[name]+=1
            else:raise FloatingPointError('M1 pilot exceeded32 AMP replays at unchanged successful cursor')
            with geometry.batch_checks():
                for p in model.parameters():geometry.finite(p,'postupdate parameter')
                for state in opt.state.values():
                    for v in state.values():
                        if isinstance(v,torch.Tensor):geometry.finite(v,'Adam state')
            np.add.at(edges[name],edge_rows,1);np.add.at(positive[name],left[:1638],1);np.add.at(positive[name],right[:1638],1)
            np.add.at(negative[name],left[1638:],1);np.add.at(negative[name],right[1638:],1)
            chains[name]=hashlib.sha256(bytes.fromhex(chains[name])+bytes.fromhex(digest)).hexdigest()
            torch.cuda.synchronize();record['arms'][name]=dict(seconds=time.monotonic()-t,loss=float(loss),display=float(parts['display']),hidden=float(parts['hidden']),scale_penalty=float(parts['scale_penalty']),amp_scale=scaler.get_scale())
            del overview,e,v,raw,loss,parts
        accepted=update+1;record['complete_three_arm_seconds']=time.monotonic()-before;records.append(record)
        if accepted%8==0:write(out/'progress.json',dict(successful_updates_each=accepted,required_pilot_updates=64,last=record,records=records,elapsed_seconds=time.monotonic()-begun))
    save(accepted)
    previous=read(spec['reference_result'])['result']
    for name in models:
        before=torch.load(checked(previous['exports'][name]['restart']),map_location='cpu',weights_only=False)
        after=torch.load(checked(exports[name]['restart']),map_location='cpu',weights_only=False)
        def same(a,b):
            if isinstance(a,torch.Tensor):return torch.equal(a,b)
            if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
            if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
            return a==b
        for key in ('model','optimizer','amp','successful_updates','attempts','skips','event_chain','next_event_update'):
            if not same(before[key],after[key]):raise AssertionError('Batched checks changed complete64update trajectory '+name+'/'+key)
    for name in models:
        exports[name]['positive_edge_counts']=save_array(out/'retained'/name/'edge-counts.npy',edges[name])
        exports[name]['positive_endpoint_counts']=save_array(out/'retained'/name/'positive-endpoint-counts.npy',positive[name])
        exports[name]['negative_endpoint_counts']=save_array(out/'retained'/name/'negative-endpoint-counts.npy',negative[name])
    rates={name:max(sum(r['arms'][name]['seconds'] for r in records[start:start+16])/16 for start in (32,48)) for name in models}
    gather=max(sum(r['event_gather_seconds'] for r in records[start:start+16])/16 for start in (32,48))
    forecast=1.25*161551*(sum(rates.values())+gather)
    return dict(successful_updates_each=accepted,unchanged64update_model_optimizer_amp_event_bytes=True,records=records,exports=exports,native=native_result,initial_source=bind(spec['source_result']),
        attempts=attempts,skips=skips,event_chains=chains,setup_seconds=setup,checkpoint_seconds=timings,worst_steady16_arm_seconds=rates,
        three_full_root_fit_variable_forecast_seconds=forecast,headroom=1.25,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        scope='Full original16384-event packs and all3 fresh roots, bodyAMP/postbodyFP32/FP64geometry.64acceptedupdates perarm are cost-only; no candidate evaluation. Fourhead/projection/scoring complete-cost forecast still required; no production admission or family rejection.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=globals()[spec['operation']](spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
