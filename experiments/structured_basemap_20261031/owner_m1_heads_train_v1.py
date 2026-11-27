"""Complete four original M1 heads, shared events, frozen frames and role exports."""
from pathlib import Path
import copy
import hashlib
import sys
import signal
import time
import traceback
from .durable_common import bind, checked, read, write


def train(spec, out, np, torch):
    from . import m1_components_v1 as components, m1_geometry_batched_v1 as geometry
    from .m1_local_events_v1 import local_pack, pack_digest
    from .owner_r4_assets_v1 import save_array
    from .p4_training_v5 import atomic_torch_save
    from .p2_training_v4 import clone_tree
    components.geometry = geometry
    source = read(spec['source_result'])['result']
    projection = read(spec['projection_result'])['result']
    local = read(spec['local_graph_result'])['result']
    if projection.get('pilot', True) or local.get('pilot', True): raise ValueError('Production final-root features/local graph required')
    begun=time.monotonic();stopping=[False];signal.signal(signal.SIGTERM,lambda *_:stopping.__setitem__(0,True))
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
                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), pilot=False,
                    records=records,source=bind(spec['source_result']),projection=bind(spec['projection_result']),local=bind(spec['local_graph_result']))
    def save(update):
        before=time.monotonic()
        atomic_torch_save(out/'retained'/f'restart-u{update}.pt',state(update))
        for name, model in models.items():
            folder=out/'retained'/name
            folder.mkdir(exist_ok=True)
            atomic_torch_save(folder/f'model-u{update}.pt',dict(model=clone_tree(model.state_dict()),successful_updates=update,pilot=False))
            with torch.no_grad():
                values=model(features[name][:4096],resident_charts[:4096])
            exports[name]=dict(model=bind(folder/f'model-u{update}.pt'),coordinates=save_array(folder/f'training4096-u{update}.npy',values.cpu().numpy()))
        checkpoint_seconds.append(dict(update=update,seconds=time.monotonic()-before))
    cursor=0
    if spec.get('resume'):
        saved=torch.load(checked(spec['resume']),map_location='cpu',weights_only=False)
        if saved['source']!=bind(spec['source_result']) or saved['projection']!=bind(spec['projection_result']) or saved['local']!=bind(spec['local_graph_result']):raise ValueError('M1 head resume identities differ')
        for name in models:models[name].load_state_dict(saved['models'][name]);opts[name].load_state_dict(saved['optimizers'][name])
        cursor=saved['successful_updates'];chain=saved['event_chain'];edge_counts=saved['edge_counts'];positive_counts=saved['positive_counts'];negative_counts=saved['negative_counts'];records=saved['records'];torch.set_rng_state(saved['cpu_rng']);torch.cuda.set_rng_state(saved['cuda_rng']);del saved
    if cursor==0:save(0)
    for update in range(cursor,16384):
        if stopping[0] or time.monotonic()-begun>spec['seconds']-25:
            atomic_torch_save(out/'retained/restart-latest.pt',state(update))
            return dict(complete=False,successful_updates_each=update,required_successful_updates_each=16384,resume=bind(out/'retained/restart-latest.pt'),scope='Safe checkpoint, original complete horizon still required.')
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
                gradient_norm=float(torch.sqrt(sum((p.grad.detach().double().square().sum() for p in model.parameters()),start=loss.new_tensor(0.)))) if (update+1)%4096==0 else None
                opt.step()
                for parameter in model.parameters():geometry.finite(parameter,'head parameter')
                for values in opt.state.values():
                    for value in values.values():
                        if isinstance(value,torch.Tensor):geometry.finite(value,'head Adam')
            torch.cuda.synchronize()
            record['arms'][name]=dict(seconds=time.monotonic()-t,loss=float(loss),head_gradient_L2=gradient_norm,encoder_gradient='absent: frozen code')
        np.add.at(edge_counts,edges,1);np.add.at(positive_counts,left[:1638],1);np.add.at(positive_counts,right[:1638],1)
        np.add.at(negative_counts,left[1638:],1);np.add.at(negative_counts,right[1638:],1)
        chain=hashlib.sha256(bytes.fromhex(chain)+bytes.fromhex(event)).hexdigest()
        record['complete_seconds']=time.monotonic()-before;records.append(record)
        if update+1 in (8192,16384):save(update+1)
        with open(out/'retained/accepted-events.jsonl','a') as f:
            import json
            f.write(json.dumps(dict(update=update+1,event_sha256=event,chain=chain))+'\n')
        if (update+1)%2048==0 or update+1==16384:
            atomic_torch_save(out/'retained/restart-latest.pt',state(update+1))
            write(out/'progress.json',dict(successful_updates_each=update+1,required_successful_updates_each=16384,event_chain=chain,elapsed_seconds=time.monotonic()-begun))
            write(out/'retained/trajectory.json',dict(records=records))
    # Original proper similarity frames fit only on fixed training alignment rows.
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
    # Fixed frames transform all original query/reference roles; no head refit.
    def frame_values(raw, membership, frame):
        result=np.empty_like(raw)
        for chart in range(16):
            positions=np.flatnonzero(membership==chart);f=frame[chart]
            result[positions]=(f[0]*(raw[positions].astype(np.float64)@f[1:10].reshape(3,3))+f[10:13]).astype(np.float32)
        if not np.isfinite(result).all():raise FloatingPointError('Nonfinite framed M1 display')
        return result
    displayed={'train':{}}
    for name in models:
        raw=array(projected[name]);frame=array(frames[name]);displayed['train'][name]=dict(raw=projected[name],display=save_array(out/'retained'/(name+'-train-display.npy'),frame_values(raw,charts,frame)))
    evaluation=read(spec['evaluation_projection_result'])['result']
    for role,record in evaluation['roles'].items():
        membership=array(record['charts']);displayed[role]={}
        for name,m in models.items():
            values=np.load(checked(record['features'][name]),mmap_mode='r',allow_pickle=False);raw=np.empty((len(values),3),np.float32)
            with torch.no_grad():
                for first in range(0,len(values),4096):
                    count=min(4096,len(values)-first);f=np.zeros((4096,32),np.float32);c=np.zeros(4096,np.int64);f[:count]=values[first:first+count];c[:count]=membership[first:first+count]
                    raw[first:first+count]=m(torch.as_tensor(f,device=device),torch.as_tensor(c,device=device))[:count].cpu().numpy()
            values._mmap.close();frame=array(frames[name]);folder=out/'retained'/role;folder.mkdir(exist_ok=True)
            displayed[role][name]=dict(raw=save_array(folder/(name+'-raw.npy'),raw),display=save_array(folder/(name+'-display.npy'),frame_values(raw,membership,frame)))
    exposure=dict(edge_counts=save_array(out/'retained/edge-counts.npy',edge_counts),positive_endpoint_counts=save_array(out/'retained/positive-endpoint-counts.npy',positive_counts),negative_endpoint_counts=save_array(out/'retained/negative-endpoint-counts.npy',negative_counts))
    return dict(complete=True,successful_updates_each=16384,attempted_updates_each=16384,skipped_updates=0,replayed_updates=0,exports=exports,checkpoint_seconds=checkpoint_seconds,event_chain=chain,event_tape=bind(out/'retained/accepted-events.jsonl'),trajectory=bind(out/'retained/trajectory.json'),restart=bind(out/'retained/restart-latest.pt'),exposure=exposure,
        frames=frames,frame_rows=frame_rows,full1M_raw_heads=projected,full1M_head_projection_seconds=projection_seconds,frame_and_projection_seconds=frame_seconds,displayed=displayed,
        source=bind(spec['source_result']),projection=bind(spec['projection_result']),local_graph=bind(spec['local_graph_result']),evaluation_projection=bind(spec['evaluation_projection_result']),scientific=spec['scientific'],
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),scope='All four original fresh heads completed16384successfulupdates on identical frozen finalEcommon windows andaccepted weighted events. Actual canonicalraw/framed3D outputs fortraining,cleanreference,dev,fitted persisted. Quality/native/serving/exposure analyses remain separate; no promotion claim.')



def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=train(spec,out,np,torch)
        write(out/'result.json',dict(status='complete' if result['complete'] else 'checkpointed',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
