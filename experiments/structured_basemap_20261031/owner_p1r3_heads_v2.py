"""Original P1 R3 Hadd fits on the two fully qualified final routing trees.

No pilot weights enter this fit. Frozen event, objective and model functions are
shared with the completed cost probe. Both original head horizons are required.
"""
from pathlib import Path
import copy, gc, hashlib, math, os, signal, sys, time, traceback
from .durable_common import bind, checked, read, write
from .owner_p1r3_fit_v1 import resolve_producers
from .numpy_checkpoint_v1 import stream_arrays


def run(spec,out,np,torch):
    from . import p1r3_components_v1 as model,p1r3_events_v1 as events
    from .owner_m1_events_v1 import alias_table
    from .owner_r4_assets_v1 import save_array
    from .p2_training_v4 import clone_tree
    from .p4_training_v5 import atomic_torch_save
    from .p1_pipeline_v1 import clamp_known_import_effects
    clamp_known_import_effects();start=time.monotonic();science=read(checked(spec['scientific']));graph=read(checked(spec['graph_result']))['result'];routes=read(checked(spec['route_result']))['result'];probes=read(checked(spec['probe_result']))['result']
    arm=spec['arm'];target=int(spec['successful_updates']);role_sha=science['source']['roles']['sha256'];device='cuda:0'
    if arm not in ('beta0','beta025') or target!=81920:raise ValueError('Original complete head and horizon required')
    if routes['successful_updates_each']!=40960 or not routes['complete_fit']:raise ValueError('Complete final paired routing is required')
    if not probes['all_hard_trees_qualified'] or any(probes['probes'].get(a+'-hard',{}).get('status')!='complete' or not probes['probes'][a+'-hard']['qualified'] for a in ('beta0','beta025')):
        return dict(complete_fit=False,status='original_hard_tree_prerequisite_unmet',route=spec['route_result'],probe=spec['probe_result'],scientific=spec['scientific'],scientific_scope='Only this registered hard-tree consumer is undefined. Retain complete routing/probe evidence and continue its independent diagnostics; no whole-family rejection.')
    def array(b,mmap=None):return np.load(checked(b),mmap_mode=mmap,allow_pickle=False)
    resident=torch.as_tensor(array(routes['canonical_source']['t']),device=device);root_y=torch.as_tensor(array(routes['canonical_source']['root']),device=device)
    path=array(routes['exports'][arm]['path']);path_gpu=torch.as_tensor(path,device=device)
    left=array(graph['graph_arrays']['left'],'r');right=array(graph['graph_arrays']['right'],'r');weight=array(graph['graph_arrays']['weight'],'r');assets={k:array(graph['arrays'][k],'r') for k in ('positive_ordinals','stable_id_order','exclusion_offsets','exclusion_targets')}
    ids=array(graph['roles']['ids']);families=array(graph['roles']['families']);ordinals=assets['positive_ordinals'];members=assets['stable_id_order'];eoff=assets['exclusion_offsets'];etarget=assets['exclusion_targets']
    began=time.monotonic();edge_offsets,edge_index,edge_mass=events.node_edge_index(path,left,right,ordinals,weight);edge_threshold,edge_alias=events.segmented_alias(edge_offsets,edge_index,weight,edge_mass);node_mass=np.zeros(31,np.float64);member_offsets=[0];member_parts=[];incidence_nodes=[];incidence_anchors=[]
    for node in range(31):
        if node:
            depth=int(math.log2(node+1))-1;rows=members[path[members,depth]==node];positive=rows[edge_mass[depth,rows]>0];node_mass[node]=math.fsum(float(v) for v in edge_mass[depth,rows]);incidence_nodes.append(np.full(len(positive),node,np.int32));incidence_anchors.append(positive);member_parts.append(rows);member_offsets.append(member_offsets[-1]+len(rows))
        else:member_parts.append(np.empty(0,np.int64));member_offsets.append(0)
    node_threshold=np.ones(31,np.float64);node_alias=np.arange(31,dtype=np.int32);depth_mass=np.zeros(4,np.float64)
    for depth in range(4):
        lo=2**(depth+1)-1;hi=2**(depth+2)-1;mass=node_mass[lo:hi]
        if np.any(mass<=0):raise FloatingPointError('Qualified actual node lacks positive mass')
        q,a,_,_=alias_table(mass);node_threshold[lo:hi]=q;node_alias[lo:hi]=a+lo;depth_mass[depth]=math.fsum(float(v) for v in mass)
    node_members=np.concatenate(member_parts);member_offsets=np.asarray(member_offsets,np.int64);inc_nodes=np.concatenate(incidence_nodes);inc_anchors=np.concatenate(incidence_anchors);cycle=events.IncidenceCycle(inc_nodes,inc_anchors,role_sha)
    del member_parts,incidence_nodes,incidence_anchors;gc.collect();index_seconds=time.monotonic()-began
    head=model.Hadd().to(device);optimizer=model.adam(head.parameters());updates=0;chain='0'*64;history=[];exports={};endpoints={};parity={};seconds=[]
    exposure=None if spec.get('resume') else dict(edge_counts=np.zeros(len(left),np.uint32),edge_seen_by_depth=np.zeros((4,len(left)),np.bool_),positive_anchors_by_depth=np.zeros((4,len(ids)),np.uint32),positive_endpoints=np.zeros(len(ids),np.uint32),negative_endpoints=np.zeros(len(ids),np.uint32),positive_events_by_node=np.zeros(31,np.uint64),negative_events_by_node=np.zeros(31,np.uint64),empty_negative_by_node=np.zeros(31,np.uint64),importance_sum=np.zeros(31,np.float64),importance_squared_sum=np.zeros(31,np.float64),importance_min=np.full(31,np.inf),importance_max=np.zeros(31,np.float64),gradient_U_updates=np.zeros(30,np.uint32),gradient_V_updates=np.zeros(30,np.uint32),negative_attempts=0,negative_fallbacks=0)
    if spec.get('resume'):
        state=torch.load(checked(spec['resume']),map_location='cpu',weights_only=False)
        if state['scientific']!=spec['scientific'] or state['arm']!=arm or state['route']!=spec['route_result']:raise ValueError('Original head resume identity mismatch')
        head.load_state_dict(state['head']);optimizer.load_state_dict(clone_tree(state['optimizer']));cycle.restore(state['cycle']);updates=state['updates'];chain=state['chain'];history=state['history'];exposure=state['exposure'];exports=state['exports'];endpoints=state['endpoints'];parity=state['resume_parity'];torch.set_rng_state(state['rng_cpu']);torch.cuda.set_rng_state(state['rng_cuda']);del state
    resumed=updates;stop=[False];signal.signal(signal.SIGTERM,lambda *args:stop.__setitem__(0,True));tape=(out/'retained/accepted-events.sha256').open('xb',buffering=0)
    inherited_tape=None
    if resumed:
        original_tape=Path(checked(spec['resume_tape'])).read_bytes()
        prefix=original_tape[:resumed*32]
        if len(prefix)!=resumed*32:raise ValueError('Resume tape lacks the committed prefix')
        prefix_chain='0'*64
        for offset in range(0,len(prefix),32):prefix_chain=hashlib.sha256(bytes.fromhex(prefix_chain)+prefix[offset:offset+32]).hexdigest()
        if prefix_chain!=chain:raise ValueError('Saved resume state and committed tape prefix differ')
        tape.write(prefix)
        inherited_tape=dict(binding=spec['resume_tape'],committed_prefix_updates=resumed,
            discarded_post_checkpoint_records=len(original_tape)//32-resumed,
            scope='Copy only the exact committed prefix. Later work from the failed attempt remains charged and is replayed from the saved optimizer/event state.')
        del original_tape,prefix

    def checkpoint(label):
        value=dict(scientific=spec['scientific'],arm=arm,target=target,updates=updates,route=spec['route_result'],probe=spec['probe_result'],head=clone_tree(head.state_dict()),optimizer=clone_tree(optimizer.state_dict()),cycle=cycle.state(),chain=chain,history=history,exposure=exposure,exports=exports,endpoints=endpoints,resume_parity=parity,rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state(),resumed_from=spec.get('resume'),new_tape_start=0,inherited_tape=inherited_tape)
        dest=out/'retained'/(label+'.pt');atomic_torch_save(dest,stream_arrays(value));return bind(dest)
    def make_pack(update):
        nodes,anchors=cycle.take();pack=events.head_pack(update,nodes,anchors,len(inc_nodes),edge_offsets,edge_index,edge_mass,edge_threshold,edge_alias,right,node_members,member_offsets,node_threshold,node_alias,depth_mass,families,eoff,etarget,*events.stage_key(role_sha,'headpositive'),*events.stage_key(role_sha,'headnegative'))
        a,b,requested,depth,importance,ordinal,attempts,fallback=pack;unique,inverse=np.unique(np.r_[a,b.clip(0)],return_inverse=True);ind=torch.as_tensor(unique,device=device);args=[torch.as_tensor(v,device=device) for v in (inverse[:6144],inverse[6144:],depth,importance)];return pack,ind,args
    def one_step(ind,args,net=None,opt=None):
        net=head if net is None else net;opt=optimizer if opt is None else opt;opt.zero_grad(set_to_none=True);coordinates=net(resident[ind],root_y[ind],path_gpu[ind]);loss=model.head_loss(coordinates,*args)
        if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite original Hadd objective')
        loss.backward();parameters=list(net.parameters());norm=torch.nn.utils.clip_grad_norm_(parameters,5,error_if_nonfinite=True,foreach=False)
        bearing=torch.stack(((net.U.grad!=0).flatten(1).any(1),(net.V.grad!=0).flatten(1).any(1))).cpu().numpy();opt.step()
        if not bool(torch.stack([torch.isfinite(p).all() for p in parameters]).all()):raise FloatingPointError('Nonfinite accepted head parameter')
        return dict(loss=float(loss.detach()),gradient_norm=float(norm.detach())),bearing
    def equal(a,b):
        if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.cpu(),b.cpu())
        if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        if isinstance(a,np.ndarray):return np.array_equal(a,b)
        return a==b
    def export():
        folder=out/'retained'/('u'+str(updates));folder.mkdir(exist_ok=True)
        shape=(1000000,4,3);raw_path=folder/'training-raw.npy';compiled_path=folder/'training-compiled.npy'
        raw=np.lib.format.open_memmap(raw_path,mode='w+',dtype=np.float32,shape=shape)
        compiled=np.lib.format.open_memmap(compiled_path,mode='w+',dtype=np.float32,shape=shape)
        delta=0.;maximum=0.
        with torch.no_grad():
            for first in range(0,1000000,4096):
                n=min(4096,1000000-first);t=torch.zeros((4096,64),device=device);r=torch.zeros((4096,3),device=device);p=torch.as_tensor(np.tile(np.array([1,3,7,15],np.int64),(4096,1)),device=device);t[:n]=resident[first:first+n];r[:n]=root_y[first:first+n];p[:n]=path_gpu[first:first+n]
                ra=head(t,r,p,canonical=True)[:n].cpu().numpy();co=head(t,r,p,canonical=True,compiled=True)[:n].cpu().numpy()
                if not np.isfinite(ra).all() or not np.isfinite(co).all():raise FloatingPointError('Nonfinite complete named-view export')
                raw[first:first+n]=ra;compiled[first:first+n]=co
                delta=max(delta,float(np.max(np.abs(ra.astype(np.float64)-co.astype(np.float64)))))
                maximum=max(maximum,float(np.max(np.abs(ra))))
        raw.flush();compiled.flush();raw._mmap.close();compiled._mmap.close()
        for path in (raw_path,compiled_path):
            with path.open('rb') as handle:os.fsync(handle.fileno())
        def array_binding(path):return dict(**bind(path),shape=list(shape),dtype='float32',logical_bytes=48000000)
        tolerance=1e-5*max(1,maximum)
        result=dict(raw=array_binding(raw_path),compiled=array_binding(compiled_path),max_difference=delta,tolerance=tolerance,compilation_pass=delta<=tolerance,scope='All original training1M rows and four actual prefix functions; identical fixed4096 placement arithmetic, streamed export and bounded FP64 difference reduction. Raw geometry remains diagnostic if compiled qualification fails.')
        del raw,compiled;gc.collect();return result
    try:
        for update in range(updates,target):
            if stop[0] or time.monotonic()-start>spec['seconds']-50:
                checkpoint('latest');raise InterruptedError('Common committed head checkpoint retained before bound')
            began=time.monotonic();pack,ind,args=make_pack(update);observation,bearing=one_step(ind,args);a,b,requested,depth,importance,ordinal,attempts,fallback=pack;valid=b>=0
            actual_right=np.full(len(b),-1,np.int64);actual_right[valid]=ids[b[valid]];digest=events.digest('heads',update,ids,dict(left_ID=ids[a],right_ID=actual_right,requested_node=requested,original_edge=ordinal,target=np.r_[np.ones(1024,np.uint8),np.zeros(5120,np.uint8)],importance=importance,empty=b<0,attempts=attempts,fallback=fallback));chain=hashlib.sha256(bytes.fromhex(chain)+bytes.fromhex(digest)).hexdigest();tape.write(bytes.fromhex(digest))
            positive=ordinal>=0;np.add.at(exposure['edge_counts'],ordinal[positive],1);exposure['edge_seen_by_depth'][depth[positive],ordinal[positive]]=True;np.add.at(exposure['positive_anchors_by_depth'],(depth[positive],a[positive]),1);np.add.at(exposure['positive_endpoints'],a[positive],1);np.add.at(exposure['positive_endpoints'],b[positive],1);np.add.at(exposure['negative_endpoints'],a[~positive],1);np.add.at(exposure['negative_endpoints'],b[(~positive)&valid],1)
            np.add.at(exposure['positive_events_by_node'],requested[positive],1);np.add.at(exposure['negative_events_by_node'],requested[~positive],1);np.add.at(exposure['empty_negative_by_node'],requested[~valid],1);np.add.at(exposure['importance_sum'],requested[positive],importance[positive].astype(np.float64));np.add.at(exposure['importance_squared_sum'],requested[positive],importance[positive].astype(np.float64)**2);np.minimum.at(exposure['importance_min'],requested[positive],importance[positive]);np.maximum.at(exposure['importance_max'],requested[positive],importance[positive]);exposure['gradient_U_updates']+=bearing[0];exposure['gradient_V_updates']+=bearing[1];exposure['negative_attempts']+=int(attempts[1024:].sum());exposure['negative_fallbacks']+=int(fallback[1024:].sum())
            torch.cuda.synchronize();updates=update+1;seconds.append(time.monotonic()-began)
            if updates<=16 or updates%256==0 or updates==target:history.append(dict(update=updates,**observation,complete_step_seconds=seconds[-1],event_chain=chain,cycle_epoch=cycle.epoch,cycle_cursor=cycle.cursor))
            if updates==32:checkpoint('restart-probe-u32')
            if updates==33:
                saved=torch.load(out/'retained/restart-probe-u32.pt',map_location='cpu',weights_only=False);rng=(torch.get_rng_state(),torch.cuda.get_rng_state());current_cycle=cycle.state();cycle.restore(saved['cycle']);pack2,ind2,args2=make_pack(update)
                if not all(np.array_equal(x,y) for x,y in zip(pack,pack2)):raise AssertionError('Persisted32to33 incidence cycle changed event')
                if not equal(cycle.state(),current_cycle):raise AssertionError('Persisted32to33 cycle continuation differs')
                net=model.Hadd().to(device);net.load_state_dict(saved['head']);opt=model.adam(net.parameters());opt.load_state_dict(clone_tree(saved['optimizer']));one_step(ind2,args2,net,opt);parity=dict(model=equal(net.state_dict(),head.state_dict()),optimizer=equal(opt.state_dict(),optimizer.state_dict()),events=True,cycle=True)
                if not all(parity.values()):raise AssertionError('Persisted32to33 head continuation differs')
                torch.set_rng_state(rng[0]);torch.cuda.set_rng_state(rng[1]);del saved,net,opt,current_cycle;gc.collect()
            if updates in (40960,81920):
                exports[str(updates)]=export();endpoints[str(updates)]=checkpoint('checkpoint-u'+str(updates))
            if updates%1024==0 or updates==target:
                ck=checkpoint('latest');write(out/'progress.json',dict(arm=arm,successful_updates=updates,required_updates=target,elapsed_seconds=time.monotonic()-start,checkpoint=ck,event_chain=chain))
        return dict(arm=arm,successful_updates=updates,required_updates=target,complete_fit=updates==target,checkpoints=endpoints,latest_checkpoint=bind(out/'retained/latest.pt'),exports=exports,route=spec['route_result'],probe=spec['probe_result'],scientific=spec['scientific'],graph=spec['graph_result'],canonical_source=routes['canonical_source'],path=routes['exports'][arm]['path'],resume_parity=parity,resumed_cursor=resumed,inherited_tape=inherited_tape,checkpoint_storage='NumPy dtype/shape/values reconstructed from streamed tensor archive',accepted_tape=bind(out/'retained/accepted-events.sha256'),event_chain=chain,history=history,index_seconds=index_seconds,incidences=len(inc_nodes),within_node_directed_edge_incidents=len(edge_index),node_mass=node_mass.tolist(),node_rows=np.diff(member_offsets).tolist(),steady_step_p90_seconds=float(np.quantile(seconds[-2048:],.9)) if seconds else None,peak_device_allocated=torch.cuda.max_memory_allocated(),peak_device_reserved=torch.cuda.max_memory_reserved(),scope='Original81920 Hadd updates on actual final router, with40960 midpoint and exact exposure counters. Both arms remain mandatory; raw/compiled quality, uncertainty, collisions, navigation and application serving are separate completion obligations.')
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
