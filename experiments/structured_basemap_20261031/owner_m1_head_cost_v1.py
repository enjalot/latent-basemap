"""Bounded cost pilot for all four original M1 common-window decoders."""
from pathlib import Path
import copy
import hashlib
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def cost(spec, out, np, torch):
    from . import m1_components_v1 as components, m1_geometry_batched_v1 as geometry
    from .m1_local_events_v1 import local_pack, pack_digest
    from .owner_r4_assets_v1 import save_array
    from .p4_training_v5 import atomic_torch_save
    from .p2_training_v4 import clone_tree
    components.geometry = geometry
    source = read(spec['source_result'])['result']
    projection = read(spec['projection_result'])['result']
    local = read(spec['local_graph_result'])['result']
    def array(b): return np.load(checked(b), allow_pickle=False)
    key = tuple(source['stage_keys']['chart'])
    ids = array(source['roles']['ids'])
    graph = {k:array(v) for k,v in source['graph_arrays'].items()}
    law_names = ('edge_rows','edge_offsets','edge_threshold','edge_alias','positive_charts','positive_threshold','positive_alias','negative_charts','negative_threshold','negative_alias','members','member_offsets')
    law = [array(local['arrays'][k]) for k in law_names]
    charts = array(projection['charts'])
    device = torch.device('cuda:0')
    resident_charts = torch.as_tensor(charts, device=device, dtype=torch.long)
    features = {k:torch.as_tensor(array(b), device=device) for k,b in projection['features'].items()}
    models = {k:m.to(device) for k,m in components.head_roster().items()}
    for name, model in models.items():
        model.load_state_dict(torch.load(checked(source['initializers'][name]), map_location=device, weights_only=False)['model'])
    opts = {k:components.optimizer(m) for k,m in models.items()}
    labels = torch.cat((torch.ones(1638, device=device), torch.zeros(14746, device=device)))
    chain = '0'*64
    edge_counts = np.zeros(len(graph['left']), np.uint32)
    positive_counts = np.zeros(len(ids), np.uint64)
    negative_counts = np.zeros(len(ids), np.uint64)
    records, exports, checkpoint_seconds = [], {}, []
    def state(update):
        return dict(models={k:clone_tree(m.state_dict()) for k,m in models.items()},
                    optimizers={k:clone_tree(o.state_dict()) for k,o in opts.items()},
                    successful_updates=update, event_chain=chain,
                    edge_counts=edge_counts.copy(), positive_counts=positive_counts.copy(), negative_counts=negative_counts.copy(),
                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), pilot=True)
    def save(update):
        before=time.monotonic()
        atomic_torch_save(out/'retained'/f'restart-u{update}.pt',state(update))
        for name, model in models.items():
            folder=out/'retained'/name
            folder.mkdir(exist_ok=True)
            atomic_torch_save(folder/f'model-u{update}.pt',dict(model=clone_tree(model.state_dict()),successful_updates=update,pilot=True))
            with torch.no_grad():
                values=model(features[name][:4096],resident_charts[:4096])
            exports[name]=dict(model=bind(folder/f'model-u{update}.pt'),coordinates=save_array(folder/f'training4096-u{update}.npy',values.cpu().numpy()))
        checkpoint_seconds.append(dict(update=update,seconds=time.monotonic()-before))
    save(0)
    for update in range(64):
        before=time.monotonic()
        left,right,requested,edges,attempts=local_pack(update,graph['left'],graph['right'],*law,*key)
        event=pack_digest(update,left,right,requested,ids,key)
        if update<2 and event!=local['event_prefixes'][str(update)]['event_sha256']:
            raise AssertionError('M1 local event prefix changed')
        unique,inverse=np.unique(np.r_[left,right],return_inverse=True)
        pos=torch.as_tensor(unique,device=device)
        a=torch.as_tensor(inverse[:16384],device=device);b=torch.as_tensor(inverse[16384:],device=device)
        record=dict(update=update+1,event_sha256=event,event_gather_seconds=time.monotonic()-before,arms={})
        for name, model in models.items():
            t=time.monotonic();opt=opts[name];opt.zero_grad(set_to_none=True)
            with geometry.batch_checks():
                y=model(features[name][pos],resident_charts[pos]);delta=y[a].double()-y[b].double()
                loss=geometry.event_loss(geometry.dot(delta,delta),labels).mean();loss.backward()
                for parameter in model.parameters():
                    if parameter.grad is None:raise FloatingPointError('Missing M1 head gradient')
                    geometry.finite(parameter.grad,'head gradient')
                opt.step()
                for parameter in model.parameters():geometry.finite(parameter,'head parameter')
                for values in opt.state.values():
                    for value in values.values():
                        if isinstance(value,torch.Tensor):geometry.finite(value,'head Adam')
            torch.cuda.synchronize()
            record['arms'][name]=dict(seconds=time.monotonic()-t,loss=float(loss))
        np.add.at(edge_counts,edges,1);np.add.at(positive_counts,left[:1638],1);np.add.at(positive_counts,right[:1638],1)
        np.add.at(negative_counts,left[1638:],1);np.add.at(negative_counts,right[1638:],1)
        chain=hashlib.sha256(bytes.fromhex(chain)+bytes.fromhex(event)).hexdigest()
        record['complete_seconds']=time.monotonic()-before;records.append(record)
        if update+1 in (32,64):save(update+1)
    # Production frame path, exercised on training-only pilot geometry.
    before=time.monotonic();alignment=array(source['preparation_orders']['alignment-rows'])
    target=array(projection['projection']['E32-scale']['root'])
    prototype_positions=array(source['prototypes']['positions'])
    frames={};frame_rows={};projected={};projection_seconds={}
    for name,model in models.items():
        model.eval();raw=np.empty((len(ids),3),np.float32)
        t=time.monotonic()
        with torch.no_grad():
            for first in range(0,len(ids),4096):
                count=min(4096,len(ids)-first)
                f=torch.zeros((4096,32),device=device);c=torch.zeros(4096,device=device,dtype=torch.long)
                f[:count]=features[name][first:first+count];c[:count]=resident_charts[first:first+count]
                raw[first:first+count]=model(f,c)[:count].cpu().numpy()
        torch.cuda.synchronize();projection_seconds[name]=time.monotonic()-t
        result=[];sizes=[]
        with torch.no_grad():
            yp=model(torch.zeros((4096,32),device=device),torch.cat((torch.arange(16,device=device),torch.zeros(4080,device=device,dtype=torch.long))))[:16].cpu().numpy()
        for chart in range(16):
            positions=alignment[charts[alignment]==chart][:4096];sizes.append(len(positions))
            y=raw[positions].astype(np.float64);x=target[positions].astype(np.float64)
            fallback=len(positions)==0;rank=0;scale=1.;rotation=np.eye(3)
            if not fallback:
                ym=y.mean(0);xm=x.mean(0);yc=y-ym;xc=x-xm
                singular=np.linalg.svd(yc,compute_uv=False)
                rank=int(np.sum(singular>max(len(y),3)*np.finfo(np.float64).eps*singular[0])) if len(singular) and singular[0]>0 else 0
                if rank>=2:
                    u,s,vt=np.linalg.svd(yc.T@xc);d=np.array([1.,1.,np.sign(np.linalg.det(u@vt))]);rotation=(u*d)@vt
                    scale=float(np.sum(s*d)/np.sum(yc*yc));fallback=scale<=0
                else:fallback=True
            if fallback:
                scale=1.;rotation=np.eye(3);translation=target[prototype_positions[chart]].astype(np.float64)-yp[chart].astype(np.float64)
            else:translation=xm-scale*(ym@rotation)
            frame=np.r_[scale,rotation.ravel(),translation]
            if not np.isfinite(frame).all():raise FloatingPointError('Nonfinite M1 frame')
            result.append(frame)
        frames[name]=save_array(out/'retained'/(name+'-frames.npy'),np.asarray(result));frame_rows[name]=sizes
        projected[name]=save_array(out/'retained'/(name+'-raw-head1M.npy'),raw)
    frame_seconds=time.monotonic()-before
    rates={name:max(sum(v['arms'][name]['seconds'] for v in records[first:first+16])/16 for first in (32,48)) for name in models}
    gather=max(sum(v['event_gather_seconds'] for v in records[first:first+16])/16 for first in (32,48))
    return dict(successful_updates_each=64,records=records,exports=exports,checkpoint_seconds=checkpoint_seconds,
                event_chain=chain,worst_steady16_arm_seconds=rates,worst_steady16_event_gather_seconds=gather,
                four_full_head_variable_forecast_seconds=1.25*16384*(sum(rates.values())+gather),
                frames=frames,frame_rows=frame_rows,full1M_raw_heads=projected,full1M_head_projection_seconds=projection_seconds,
                frame_and_projection_seconds=frame_seconds,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                scope='Original allfour16384-event chart heads measured for64successfulupdates on frozen cost-pilot roots; training-only. Savedpilotinitial/intermediate/finalmodels,coordinates,events andexposure. Noquality claim orproductionwarmstart. Exactrestart/observers andfullCPUscorer/serving forecast remain separate.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=cost(spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
