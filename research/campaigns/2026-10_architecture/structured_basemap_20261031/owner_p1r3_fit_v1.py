"""Registered P1 R3 warm and paired routing stages, with durable common cursors.

The scientific functions and event generation are the same bound functions used
by the completed cost probe. Each routing stage waits only for its own frozen
probe dependency. Saved-model application consumers remain independent.
"""
from pathlib import Path
import copy, gc, hashlib, os, signal, sys, time, traceback
from .durable_common import ROOT, bind, checked, read, write


def resolve_producers(spec):
    """Resolve only predeclared scheduler producers, then bind their receipts."""
    for field,producer in spec.get('producer_ids',{}).items():
        receipt=read(ROOT/'owner-execution/jobs'/producer/'receipt.json')
        value=spec[field];binding=bind(value) if isinstance(value,str) else value
        if receipt['status']!='complete' or receipt['result']!=binding:raise ValueError('Producer result/receipt mismatch: '+field)
        checked(binding);spec[field]=binding


def run(spec,out,np,torch):
    from . import p1r3_components_v1 as model,p1r3_events_v1 as events,p1r3_probes_v1 as probes
    from .owner_r4_assets_v1 import save_array
    from .p2_training_v4 import clone_tree
    from .p4_training_v5 import atomic_torch_save
    from .p1_pipeline_v1 import clamp_known_import_effects
    clamp_known_import_effects();start=time.monotonic();science=read(checked(spec['scientific']));graph=read(checked(spec['graph_result']))['result'];pilot=read(checked(spec['cost_result']))['result']
    stage=spec['stage'];target=int(spec['successful_updates']);role_sha=science['source']['roles']['sha256']
    if (stage=='warm' and target!=20480) or (stage=='route' and target not in (20480,40960)):raise ValueError('Original complete stage horizon required')
    if stage not in ('warm','route'):raise ValueError('Unknown stage')
    def array(b,mmap=None):return np.load(checked(b),mmap_mode=mmap,allow_pickle=False)
    t_host=array(pilot['canonical_source']['t']);resident=torch.as_tensor(t_host,device='cuda:0');del t_host
    if tuple(resident.shape)!=(1000000,64):raise ValueError('Full fixed PCA source required')
    left=array(graph['graph_arrays']['left'],'r');right=array(graph['graph_arrays']['right'],'r');weight=array(graph['graph_arrays']['weight'],'r')
    assets={k:array(graph['arrays'][k],'r') for k in ('positive_ordinals','alias_threshold','alias_target','stable_id_order','exclusion_offsets','exclusion_targets')}
    ids=array(graph['roles']['ids']);families=array(graph['roles']['families']);ordinals=assets['positive_ordinals'];members=assets['stable_id_order'];eoff=assets['exclusion_offsets'];etarget=assets['exclusion_targets']
    names=['warm'] if stage=='warm' else ['beta0','beta025'];encoders={};routers={};opts={};probe_costs={};probe_record=None;updates=0;chain='0'*64;history=[];exports={};seconds=[]
    exposure=dict(edge_counts=np.zeros(len(left),np.uint32),positive_endpoints=np.zeros(len(ids),np.uint32),negative_endpoints=np.zeros(len(ids),np.uint32),uniformA=np.zeros(len(ids),np.uint32),uniformB=np.zeros(len(ids),np.uint32),negative_attempts=0,negative_fallbacks=0,empty_negative_atoms=0)
    template=model.Encoder()
    for name in names:
        encoders[name]=copy.deepcopy(template).to('cuda:0');opts[name]=model.adam(encoders[name].parameters())
    if stage=='route':
        if spec.get('previous_route_result'):
            previous=read(checked(spec['previous_route_result']))['result'];restart=checked(previous['checkpoint']);initial=None
        else:
            previous=read(checked(spec['warm_result']))['result'];initial=torch.load(checked(previous['checkpoint']),map_location='cpu',weights_only=False);restart=None
        for name in names:
            routers[name]=model.Router().to('cuda:0')
            if initial is not None:
                encoders[name].load_state_dict(initial['encoders']['warm']);opts[name].load_state_dict(clone_tree(initial['optimizers']['warm']))
                routers[name].load_state_dict(torch.load(checked(previous['initialized_router']),map_location='cpu',weights_only=False)['router'])
            opts[name].add_param_group(dict(params=list(routers[name].parameters())))
        probe_record=read(checked(spec['probe_result']))['result']
        if not probe_record['all_soft_probes_qualified']:raise ValueError('Own frozen source probe did not qualify')
        for name in names:
            entry=probe_record['probes'].get(name,probe_record['probes'].get('common'))
            if entry is None:raise ValueError('Missing original frozen probe')
            probe_costs[name]=torch.as_tensor(array(entry['residuals_fp32']),device='cuda:0')
    else:restart=None
    if spec.get('resume'):restart=checked(spec['resume'])
    if restart is not None:
        state=torch.load(restart,map_location='cpu',weights_only=False)
        if state['scientific']!=spec['scientific'] or state['stage']!=stage or state['canonical_source']!=pilot['canonical_source']:raise ValueError('Resume identity mismatch')
        updates=state['updates'];chain=state['chain'];history=state['history'];exposure=state['exposure']
        if updates>target:raise ValueError('Resume passed registered endpoint')
        for name in names:
            encoders[name].load_state_dict(state['encoders'][name]);opts[name].load_state_dict(clone_tree(state['optimizers'][name]))
            if stage=='route':routers[name].load_state_dict(state['routers'][name])
        torch.set_rng_state(state['rng_cpu']);torch.cuda.set_rng_state(state['rng_cuda'])
        del state
    resumed=updates;stop=[False];signal.signal(signal.SIGTERM,lambda *args:stop.__setitem__(0,True))
    tape=(out/'retained/accepted-events.sha256').open('xb',buffering=0)
    def checkpoint(label):
        record=dict(scientific=spec['scientific'],stage=stage,target=target,updates=updates,chain=chain,history=history,exposure=exposure,canonical_source=pilot['canonical_source'],probe=spec.get('probe_result'),encoders={k:clone_tree(v.state_dict()) for k,v in encoders.items()},routers={k:clone_tree(v.state_dict()) for k,v in routers.items()},optimizers={k:clone_tree(v.state_dict()) for k,v in opts.items()},rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state(),resumed_from=spec.get('resume',spec.get('previous_route_result')),new_tape_start=resumed)
        path=out/'retained'/(label+'.pt');atomic_torch_save(path,record);return bind(path)
    def make_pack(update):
        k0,k1=events.stage_key(role_sha,stage);pack=events.code_pack(update,left,right,ordinals,assets['alias_threshold'],assets['alias_target'],members,families,eoff,etarget,k0,k1)
        A=events.uniform_pack(update,1000000,*events.stage_key(role_sha,'uniformA')) if stage=='route' else None
        B=events.uniform_pack(update,1000000,*events.stage_key(role_sha,'uniformB')) if stage=='route' else None
        a,b,negative,ordinal,attempts,fallback=pack;pieces=[a,b,negative.clip(0).ravel()]
        if A is not None:pieces.extend((A,B))
        unique,inverse=np.unique(np.concatenate(pieces),return_inverse=True);args=[torch.as_tensor(v,device='cuda:0') for v in (inverse[:1024],inverse[1024:2048],inverse[2048:18432].reshape(1024,16),negative>=0)]
        if A is not None:args.extend(torch.as_tensor(v,device='cuda:0') for v in (inverse[18432:19456],inverse[19456:20480]))
        return pack,A,B,torch.as_tensor(unique,device='cuda:0'),args
    def one_step(name,update,pack,A,B,indices,args,encoder=None,router=None,optimizer=None):
        encoder=encoders[name] if encoder is None else encoder;optimizer=opts[name] if optimizer is None else optimizer
        if stage=='route':router=routers[name] if router is None else router
        optimizer.zero_grad(set_to_none=True);z=encoder(resident[indices])
        if stage=='warm':loss=model.code_loss(z,*args);parts=dict(code=loss)
        else:loss,parts=model.route_parts(z,router,*args,probe_costs[name][torch.as_tensor(A,device='cuda:0')],0. if name=='beta0' else .25)
        if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite original objective')
        loss.backward();parameters=list(encoder.parameters())+([] if router is None else list(router.parameters()));norm=torch.nn.utils.clip_grad_norm_(parameters,5,error_if_nonfinite=True,foreach=False);optimizer.step()
        if router is not None:router.project()
        if not bool(torch.stack([torch.isfinite(p).all() for p in parameters]).all()):raise FloatingPointError('Nonfinite accepted parameter')
        return dict(loss=float(loss.detach()),gradient_norm=float(norm.detach()),**{k:float(v.detach()) for k,v in parts.items()})
    def equal(a,b):
        if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.cpu(),b.cpu())
        if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        return a==b
    parity={}
    try:
        for update in range(updates,target):
            if stop[0] or time.monotonic()-start>spec['seconds']-40:
                checkpoint('latest');raise InterruptedError('Common committed stage checkpoint retained before bound')
            began=time.monotonic();pack,A,B,indices,args=make_pack(update);observations={}
            for name in names:observations[name]=one_step(name,update,pack,A,B,indices,args)
            a,b,negative,ordinal,attempts,fallback=pack
            actual_negative=np.full(negative.shape,-1,np.int64);valid=negative>=0;actual_negative[valid]=ids[negative[valid]]
            values=dict(left_ID=ids[a],right_ID=ids[b],negative_ID=actual_negative,original_ordinal=ordinal,requested_node=np.full(1024,-1,np.int32),target=np.ones(1024,np.uint8),importance=np.ones(1024,np.float32),empty=~valid,attempts=attempts,fallback=fallback)
            if A is not None:values.update(A_ID=ids[A],B_ID=ids[B])
            digest=events.digest(stage,update,ids,values);chain=hashlib.sha256(bytes.fromhex(chain)+bytes.fromhex(digest)).hexdigest();tape.write(bytes.fromhex(digest))
            np.add.at(exposure['edge_counts'],ordinal,1);np.add.at(exposure['positive_endpoints'],a,1);np.add.at(exposure['positive_endpoints'],b,1);np.add.at(exposure['negative_endpoints'],negative[valid],1)
            if A is not None:np.add.at(exposure['uniformA'],A,1);np.add.at(exposure['uniformB'],B,1)
            exposure['negative_attempts']+=int(attempts.sum());exposure['negative_fallbacks']+=int(fallback.sum());exposure['empty_negative_atoms']+=int((~valid).sum())
            torch.cuda.synchronize();updates=update+1;seconds.append(time.monotonic()-began)
            if updates<=16 or updates%256==0 or updates==target:history.append(dict(update=updates,arms=observations,complete_step_seconds=seconds[-1],event_chain=chain))
            if updates==32:checkpoint('restart-probe-u32')
            if updates==33:
                saved=torch.load(out/'retained/restart-probe-u32.pt',map_location='cpu',weights_only=False);rng=(torch.get_rng_state(),torch.cuda.get_rng_state())
                for name in names:
                    enc=model.Encoder().to('cuda:0');enc.load_state_dict(saved['encoders'][name]);rou=None if stage=='warm' else model.Router().to('cuda:0');opt=model.adam(enc.parameters())
                    if rou is not None:rou.load_state_dict(saved['routers'][name]);opt.add_param_group(dict(params=list(rou.parameters())))
                    opt.load_state_dict(clone_tree(saved['optimizers'][name]));one_step(name,update,pack,A,B,indices,args,enc,rou,opt)
                    parity[name]=dict(model=equal(enc.state_dict(),encoders[name].state_dict()),router=rou is None or equal(rou.state_dict(),routers[name].state_dict()),optimizer=equal(opt.state_dict(),opts[name].state_dict()))
                    if not all(parity[name].values()):raise AssertionError('Persisted32to33 continuation differs')
                    del enc,rou,opt
                torch.set_rng_state(rng[0]);torch.cuda.set_rng_state(rng[1]);del saved;gc.collect()
            if updates%1024==0 or updates==target:
                ck=checkpoint('latest');write(out/'progress.json',dict(stage=stage,successful_updates_each=updates,required_updates_each=target,elapsed_seconds=time.monotonic()-start,checkpoint=ck,chain=chain))
        final=checkpoint('checkpoint-u'+str(target));initialized=None;tree=None
        for name in names:
            folder=out/'retained'/name;folder.mkdir(exist_ok=True);code=np.empty((1000000,32),np.float32);soft=np.empty((1000000,16),np.float32) if stage=='route' else None;path=np.empty((1000000,4),np.int64) if stage=='route' else None;logits=np.empty((1000000,15),np.float32) if stage=='route' else None
            with torch.no_grad():
                for first in range(0,1000000,4096):
                    n=min(4096,1000000-first);padded=torch.zeros((4096,64),device='cuda:0');padded[:n]=resident[first:first+n];z=encoders[name](padded);code[first:first+n]=z[:n].cpu().numpy()
                    if stage=='route':
                        soft[first:first+n]=routers[name](z)[0][:n].cpu().numpy();hard,log=routers[name].hard(z);path[first:first+n]=hard[:n].cpu().numpy();logits[first:first+n]=log[:n].cpu().numpy()
            exports[name]=dict(code=save_array(folder/'training-code.npy',code))
            if stage=='warm':
                w,b,initial_path,tree=probes.initialize_tree(code,ids,left,right,ordinals);router=model.Router().to('cuda:0')
                with torch.no_grad():router.weight.copy_(torch.as_tensor(w,device='cuda:0'));router.bias.copy_(torch.as_tensor(b,device='cuda:0'))
                soft=np.empty((1000000,16),np.float32)
                with torch.no_grad():
                    for first in range(0,1000000,4096):
                        n=min(4096,1000000-first);padded=torch.zeros((4096,32),device='cuda:0');padded[:n]=torch.as_tensor(code[first:first+n],device='cuda:0');soft[first:first+n]=router(padded)[0][:n].cpu().numpy()
                atomic_torch_save(folder/'initialized-router.pt',dict(router=clone_tree(router.state_dict()),tree=tree,scientific=spec['scientific']));initialized=bind(folder/'initialized-router.pt');path=initial_path
            exports[name]['soft']=save_array(folder/'training-soft.npy',soft);exports[name]['path']=save_array(folder/'training-path.npy',path)
            if logits is not None:exports[name]['logits']=save_array(folder/'training-logits.npy',logits)
            del code,soft,path,logits;gc.collect()
        return dict(stage=stage,successful_updates_each=updates,required_updates_each=target,complete_fit=updates==target,checkpoint=final,latest_checkpoint=bind(out/'retained/latest.pt'),exports=exports,initialized_router=initialized,initial_tree=tree,scientific=spec['scientific'],graph=spec['graph_result'],canonical_source=pilot['canonical_source'],probe=spec.get('probe_result'),source_cost=spec['cost_result'],resume_parity=parity,resumed_cursor=resumed,accepted_tape=bind(out/'retained/accepted-events.sha256'),event_chain=chain,history=history,steady_step_p90_seconds=float(np.quantile(seconds[-2048:],.9)) if seconds else None,peak_device_allocated=torch.cuda.max_memory_allocated(),peak_device_reserved=torch.cuda.max_memory_reserved(),scope='Full registered warm/paired routing stage; no pilot state initializes weights. Half/full load/probe validity is evaluated from complete saved population before dependent stages. Scientific scoring and application consumers remain separate. Event exposure is exact within original support, not convergence proof.')
    finally:
        tape.close()
        for value in (*assets.values(),left,right,weight):value._mmap.close()


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic()
    try:
        resolve_producers(spec);np,torch,guard=environment(spec);result=run(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
