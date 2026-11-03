"""Bounded full-population R3 cost probe; pilot states never initialize production."""
from pathlib import Path
import copy,gc,hashlib,math,sys,time,traceback
from .durable_common import bind,checked,read,write


def cost(spec,out,np,torch):
    from . import p1r3_components_v1 as model,p1r3_events_v1 as events,p1r3_probes_v1 as probes
    from .owner_m1_events_v1 import alias_table
    from .owner_r4_assets_v1 import save_array
    from .p2_training_v4 import clone_tree
    from .p4_training_v5 import atomic_torch_save
    from .p1_pipeline_v1 import clamp_known_import_effects
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    clamp_known_import_effects();start=time.monotonic();science=read(checked(spec['scientific']));prep=read(checked(spec['pca_result']))['result'];graph=read(checked(spec['graph_result']))['result'];role_sha=science['source']['roles']['sha256'];device='cuda:0';records={};timings={}
    def progress(stage):write(out/'progress.json',dict(stage=stage,elapsed_seconds=time.monotonic()-start,records=records,timings=timings))
    def array(b,mmap=None):return np.load(checked(b),mmap_mode=mmap,allow_pickle=False)
    def timed():torch.cuda.synchronize();return time.monotonic()
    def expired():return time.monotonic()-start>spec['seconds']-20
    # Export actual fixed4096 CUDAFP32 PCA and original native3D root once.
    began=timed();center=torch.from_numpy(array(prep['arrays']['center_fp32'])).to(device);basis=torch.from_numpy(array(prep['arrays']['basis_fp32'])).to(device);scale=torch.from_numpy(array(prep['arrays']['scale_fp32'])).to(device);source=array(science['source']['training_canonical'],'r');root=ResidualBottleneckMLP(768,1024,3,num_layers=3,neck_fraction=.75).to(device).eval().requires_grad_(False);saved=torch.load(checked(science['source']['root']['model']),map_location='cpu',weights_only=False);root.load_state_dict(saved['model_state_dict']);del saved
    if sum(p.numel() for p in root.parameters())!=3546371:raise ValueError('Wrong original native3D root')
    resident=torch.empty((1000000,64),device=device);root_y=torch.empty((1000000,3),device=device)
    with torch.no_grad():
        for first in range(0,1000000,4096):
            n=min(4096,1000000-first);x=torch.zeros((4096,768),device=device);x[:n]=torch.as_tensor(np.array(source[first:first+n],copy=True),device=device);resident[first:first+n]=((x-center)@basis/scale)[:n];root_y[first:first+n]=root(x)[:n]
    source._mmap.close();del source,root,x;torch.cuda.empty_cache();timings['full1M_canonical_PCA_and_root_seconds']=timed()-began
    canonical=dict(t=save_array(out/'scratch/train-t64.npy',resident.cpu().numpy()),root=save_array(out/'scratch/train-root3.npy',root_y.cpu().numpy()));progress('canonical_source_complete')
    left=array(graph['graph_arrays']['left'],'r');right=array(graph['graph_arrays']['right'],'r');weight=array(graph['graph_arrays']['weight'],'r');assets={k:array(graph['arrays'][k],'r') for k in ('positive_ordinals','alias_threshold','alias_target','stable_id_order','exclusion_offsets','exclusion_targets')};ids=array(graph['roles']['ids']);families=array(graph['roles']['families']);ordinals=assets['positive_ordinals'];members=assets['stable_id_order'];eoff=assets['exclusion_offsets'];etarget=assets['exclusion_targets']
    def make_code(update,stage):
        k0,k1=events.stage_key(role_sha,stage);return events.code_pack(update,left,right,ordinals,assets['alias_threshold'],assets['alias_target'],members,families,eoff,etarget,k0,k1)
    def optimize(loss,opt,parameters,router=None):
        if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite R3 pilot loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(parameters,5,error_if_nonfinite=True,foreach=False);opt.step()
        if router is not None:router.project()
        if not bool(torch.stack([torch.isfinite(p).all() for p in parameters]).all()):raise FloatingPointError('Nonfinite R3 parameter after accepted update')
    def packed(pack,A=None,B=None):
        a,b,negative,ordinal,attempts,fallback=pack;pieces=[a,b,negative.clip(0).ravel()]
        if A is not None:pieces.extend((A,B))
        unique,inverse=np.unique(np.concatenate(pieces),return_inverse=True);ai=inverse[:1024];bi=inverse[1024:2048];ni=inverse[2048:18432].reshape(1024,16);parts=[torch.as_tensor(v,device=device) for v in (ai,bi,ni,negative>=0)]
        if A is not None:parts.extend(torch.as_tensor(v,device=device) for v in (inverse[18432:19456],inverse[19456:20480]))
        return torch.as_tensor(unique,device=device),parts
    def code_digest(stage,update,pack,A=None,B=None):
        a,b,negative,ordinal,attempts,fallback=pack;actual_negative=np.full(negative.shape,-1,np.int64);valid=negative>=0;actual_negative[valid]=ids[negative[valid]];values=dict(left_ID=ids[a],right_ID=ids[b],negative_ID=actual_negative,original_ordinal=ordinal,requested_node=np.full(1024,-1,np.int32),target=np.ones(1024,np.uint8),importance=np.ones(1024,np.float32),empty=~valid,attempts=attempts,fallback=fallback)
        if A is not None:values.update(A_ID=ids[A],B_ID=ids[B])
        return events.digest(stage,update,ids,values)
    def chain(previous,digest):return hashlib.sha256(bytes.fromhex(previous)+bytes.fromhex(digest)).hexdigest()
    def checkpoint(name,enc,router,head,opt,updates,hashchain):
        (out/'retained'/name).mkdir(parents=True,exist_ok=True)
        value=dict(encoder=None if enc is None else clone_tree(enc.state_dict()),router=None if router is None else clone_tree(router.state_dict()),head=None if head is None else clone_tree(head.state_dict()),optimizer=clone_tree(opt.state_dict()),successful_updates=updates,event_chain=hashchain,cost_only=True,production_initialization_forbidden=True,scientific=spec['scientific']);atomic_torch_save(out/'retained'/name/'model.pt',value);return bind(out/'retained'/name/'model.pt')
    encoder=model.Encoder().to(device);opt=model.adam(encoder.parameters());warm_times=[];warm_events=[];hashchain='0'*64;progress('warm192')
    for update in range(192):
        if expired():break
        began=timed();pack=make_code(update,'warm');indices,args=packed(pack);opt.zero_grad(set_to_none=True);z=encoder(resident[indices]);loss=model.code_loss(z,*args);optimize(loss,opt,list(encoder.parameters()));hashchain=chain(hashchain,code_digest('warm',update,pack));warm_times.append(timed()-began);warm_events.append(hashchain)
        if (update+1)%32==0:records['warm']=dict(successful_updates=update+1,seconds=warm_times);progress('warm192')
    warm_model=checkpoint('warm',encoder,None,None,opt,len(warm_times),hashchain)
    with torch.no_grad():warm_coords=model.canonical_code(encoder,resident[:65536]).cpu().numpy()
    records.setdefault('warm',{}).update(model=warm_model,event_chain=hashchain,complete192=len(warm_times)==192,coordinates=save_array(out/'retained/warm/training65536-code32.npy',warm_coords));del warm_coords
    if len(warm_times)!=192:return dict(complete_cost=False,records=records,timings=timings,production_authorized=False)
    began=timed()
    with torch.no_grad():z=model.canonical_code(encoder,resident).cpu().numpy()
    w,b,path,tree=probes.initialize_tree(z,ids,left,right,ordinals);router=model.Router().to(device)
    with torch.no_grad():router.weight.copy_(torch.as_tensor(w,device=device));router.bias.copy_(torch.as_tensor(b,device=device))
    soft=np.empty((1000000,16),np.float32)
    with torch.no_grad():
        for first in range(0,1000000,4096):soft[first:first+4096]=router(torch.as_tensor(z[first:first+4096],device=device))[0].cpu().numpy()
    timings['full1M_code_tree_soft_projection_seconds']=timed()-began;del z,path;progress('full_weighted_probe')
    began=timed();u,zeros=probes.source_u(resident.cpu().numpy());means,bases,probe_record,means64,bases64=probes.fit(u,soft);d=probes.residuals(u,means,bases);df=d.astype(np.float32);drift=float(np.max(np.abs(d-df.astype(np.float64))));timings['full1M_soft_probe_and_residual_seconds']=timed()-began;frozen_probe=torch.as_tensor(df,device=device);probe_assets={k:save_array(out/'scratch'/(k+'.npy'),v) for k,v in dict(probe_mean=means,probe_basis=bases,probe_cost=df).items()};del u,d,df,soft,means64,bases64;gc.collect()
    records['common_probe']=dict(tree=tree,probe=probe_record,source_zero_norm_rows=zeros,FP32_cost_max_drift=drift,arrays=probe_assets,qualification_scope='Pilot192 fit only; not the registered20480 warm qualification or a productionload decision.');progress('routing192_pair')
    encoders=[copy.deepcopy(encoder),copy.deepcopy(encoder)];routers=[copy.deepcopy(router),copy.deepcopy(router)];opts=[]
    for enc,rou in zip(encoders,routers):
        optim=model.adam(enc.parameters());optim.load_state_dict(copy.deepcopy(opt.state_dict()));optim.add_param_group(dict(params=list(rou.parameters())));opts.append(optim)
    del encoder,router,opt;route_times=[];hashchain='0'*64
    for update in range(192):
        if expired():break
        began=timed();pack=make_code(update,'route');A=events.uniform_pack(update,1000000,*events.stage_key(role_sha,'uniformA'));B=events.uniform_pack(update,1000000,*events.stage_key(role_sha,'uniformB'));indices,args=packed(pack,A,B)
        for enc,rou,optim,beta in zip(encoders,routers,opts,(0.,.25)):
            optim.zero_grad(set_to_none=True);z=enc(resident[indices]);loss,details=model.route_parts(z,rou,*args,frozen_probe[torch.as_tensor(A,device=device)],beta);optimize(loss,optim,list(enc.parameters())+list(rou.parameters()),rou)
        hashchain=chain(hashchain,code_digest('route',update,pack,A,B));route_times.append(timed()-began)
        if (update+1)%32==0:records['routing_pair']=dict(successful_updates_each=update+1,seconds=route_times);progress('routing192_pair')
    records['routing_pair'].update(models=[checkpoint('route-'+str(i),encoders[i],routers[i],None,opts[i],len(route_times),hashchain) for i in range(2)],event_chain=hashchain,complete192=len(route_times)==192)
    if len(route_times)!=192:return dict(complete_cost=False,records=records,timings=timings,production_authorized=False)
    del opts,frozen_probe;gc.collect();head_initial=model.Hadd().to(device);head_models=[];exports={}
    for arm in range(2):
        progress('head_index_'+str(arm));began=timed();enc=encoders[arm];rou=routers[arm];path=np.empty((1000000,4),np.int64)
        with torch.no_grad():
            for first in range(0,1000000,4096):
                block=resident[first:first+4096];padded=torch.zeros((4096,64),device=device);padded[:len(block)]=block;path[first:first+4096]=rou.hard(enc(padded))[0][:len(block)].cpu().numpy()
        edge_offsets,edge_index,edge_mass=events.node_edge_index(path,left,right,ordinals,weight);edge_threshold,edge_alias=events.segmented_alias(edge_offsets,edge_index,weight,edge_mass);node_mass=np.zeros(31,np.float64);member_offsets=[0];member_parts=[];incidence_nodes=[];incidence_anchors=[]
        for node in range(31):
            if node:
                depth=int(math.log2(node+1))-1;rows=members[path[members,depth]==node];positive=rows[edge_mass[depth,rows]>0];node_mass[node]=math.fsum(float(v) for v in edge_mass[depth,rows]);incidence_nodes.append(np.full(len(positive),node,np.int32));incidence_anchors.append(positive);member_parts.append(rows);member_offsets.append(member_offsets[-1]+len(rows))
            else:member_parts.append(np.empty(0,np.int64));member_offsets.append(0)
        node_threshold=np.ones(31,np.float64);node_alias=np.arange(31,dtype=np.int32);depth_mass=np.zeros(4,np.float64)
        for depth in range(4):
            lo=2**(depth+1)-1;hi=2**(depth+2)-1;mass=node_mass[lo:hi]
            if np.any(mass<=0):raise FloatingPointError('Pilot node has no positive mass; headcost unresolved, notproductiontree evidence')
            q,a,_,_=alias_table(mass);node_threshold[lo:hi]=q;node_alias[lo:hi]=a+lo;depth_mass[depth]=math.fsum(float(v) for v in mass)
        node_members=np.concatenate(member_parts);member_offsets=np.asarray(member_offsets,np.int64);inc_nodes=np.concatenate(incidence_nodes);inc_anchors=np.concatenate(incidence_anchors);cycle=events.IncidenceCycle(inc_nodes,inc_anchors,role_sha);head=model.Hadd().to(device);head.load_state_dict(head_initial.state_dict());optim=model.adam(head.parameters());path_gpu=torch.as_tensor(path,device=device);timings['head_'+str(arm)+'_full1M_index_seconds']=timed()-began;times=[];hashchain='0'*64;progress('head192_'+str(arm));cycle_initial=cycle.state()
        for update in range(192):
            if expired():break
            began=timed();nodes,anchors=cycle.take();pack=events.head_pack(update,nodes,anchors,len(inc_nodes),edge_offsets,edge_index,edge_mass,edge_threshold,edge_alias,right,node_members,member_offsets,node_threshold,node_alias,depth_mass,families,eoff,etarget,*events.stage_key(role_sha,'headpositive'),*events.stage_key(role_sha,'headnegative'));a,b,requested,depth,importance,ordinal,attempts,fallback=pack;unique,inverse=np.unique(np.r_[a,b.clip(0)],return_inverse=True);ind=torch.as_tensor(unique,device=device);args=[torch.as_tensor(v,device=device) for v in (inverse[:6144],inverse[6144:],depth,importance)];optim.zero_grad(set_to_none=True);coordinates=head(resident[ind],root_y[ind],path_gpu[ind]);loss=model.head_loss(coordinates,*args);optimize(loss,optim,list(head.parameters()));actual_right=np.full(len(b),-1,np.int64);actual_right[b>=0]=ids[b[b>=0]];sha=events.digest('heads',update,ids,dict(left_ID=ids[a],right_ID=actual_right,requested_node=requested,original_edge=ordinal,target=np.r_[np.ones(1024,np.uint8),np.zeros(5120,np.uint8)],importance=importance,empty=b<0,attempts=attempts,fallback=fallback));hashchain=chain(hashchain,sha);times.append(timed()-began)
            if (update+1)%32==0:records['head_'+str(arm)]=dict(successful_updates=update+1,seconds=times);progress('head192_'+str(arm))
        checkpoint_binding=checkpoint('head-'+str(arm),enc,rou,head,optim,len(times),hashchain);atomic_torch_save(out/'retained'/('head-'+str(arm))/'cycle.pt',dict(initial=cycle_initial,final=cycle.state()));records.setdefault('head_'+str(arm),{}).update(model=checkpoint_binding,complete192=len(times)==192,seconds=times,successful_updates=len(times),event_chain=hashchain,incidences=len(inc_nodes),within_node_directed_edge_incidents=len(edge_index),node_mass=node_mass.tolist(),node_rows=np.diff(member_offsets).tolist(),cycle=bind(out/'retained'/('head-'+str(arm))/'cycle.pt'))
        began=timed();y_raw=[];y_compiled=[]
        with torch.no_grad():
            for first in range(0,65536,4096):
                t=resident[first:first+4096];r=root_y[first:first+4096];p=path_gpu[first:first+4096];y_raw.append(head(t,r,p,canonical=True).cpu().numpy());y_compiled.append(head(t,r,p,canonical=True,compiled=True).cpu().numpy())
        raw=np.concatenate(y_raw);compiled=np.concatenate(y_compiled);difference=float(np.max(np.abs(raw.astype(np.float64)-compiled.astype(np.float64))));tolerance=1e-5*max(1,float(np.max(np.abs(raw))));exports[str(arm)]=dict(raw=save_array(out/'retained'/('head-'+str(arm))/'training65536-raw.npy',raw),compiled=save_array(out/'retained'/('head-'+str(arm))/'training65536-compiled.npy',compiled),path=save_array(out/'retained'/('head-'+str(arm))/'training65536-path.npy',path[:65536]),max_difference=difference,tolerance=tolerance,compilation_pass=difference<=tolerance);timings['head_'+str(arm)+'_65536_allprefix_exports_seconds']=timed()-began
        del edge_offsets,edge_index,edge_mass,edge_threshold,edge_alias,path,path_gpu,node_members,inc_nodes,inc_anchors,cycle,cycle_initial,optim,head;gc.collect();torch.cuda.empty_cache()
        if len(times)!=192:break
    for v in (*assets.values(),left,right,weight):v._mmap.close()
    return dict(complete_cost=all(records.get(k,{}).get('complete192') for k in ('warm','routing_pair','head_0','head_1')),records=records,timings=timings,canonical_source=canonical,exports=exports,peak_device_allocated=torch.cuda.max_memory_allocated(),peak_device_reserved=torch.cuda.max_memory_reserved(),production_authorized=False,scope='Actual192 updates warm, eachroute and eachhead fromcoststates only; fulloriginal1Mprobe and masks;65536allprefix exports. No quality comparisons or productionload gate. Original horizons20480/40960/81920 unchanged; productionfreshreset.',remaining='IndependentCPU128x65536 scorer and full98profile/uncertainty/deployment/closure forecast before production.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=cost(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
