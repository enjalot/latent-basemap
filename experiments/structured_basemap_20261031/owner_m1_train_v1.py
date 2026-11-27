"""Durable original three-root M1 fit, with accepted-event clocks and observers."""
from pathlib import Path
import copy
import hashlib
import signal
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def train(spec,out,np,torch):
    from . import m1_components_v1 as components,m1_geometry_batched_v1 as geometry
    from .owner_m1_events_v1 import global_pack,pack_digest
    from .p4_training_v5 import atomic_torch_save
    from .owner_r4_assets_v1 import save_array
    from .p2_training_v4 import clone_tree
    components.geometry=geometry
    source=read(spec['source_result'])['result'];device=torch.device('cuda:0');started=time.monotonic();stopping=[False]
    endpoint=spec.get('pilot_endpoint',161551)
    if endpoint!=161551 and (endpoint!=64 or not spec.get('pilot')):raise ValueError('Only original endpoint or separately registered64update cost pilot')
    signal.signal(signal.SIGTERM,lambda signum,frame:stopping.__setitem__(0,True))
    def array(b,mmap=None):return np.load(checked(b),allow_pickle=False,mmap_mode=mmap)
    graph={k:array(b) for k,b in source['graph_arrays'].items()};threshold=array(source['alias']['threshold']);alias=array(source['alias']['alias'])
    ids=array(source['roles']['ids']);key=tuple(source['stage_keys']['global']);panel=array(source['preparation_orders']['calibration-rows'])
    raw=array(source['canonical_input'],'r');resident=torch.empty((1000000,768),device=device,dtype=torch.float32)
    for first in range(0,len(raw),4096):resident[first:first+4096].copy_(torch.as_tensor(np.array(raw[first:first+4096],copy=True),device=device))
    raw._mmap.close();models={m.arm:m.to(device) for m in components.encoder_roster()}
    for name,model in models.items():model.load_state_dict(torch.load(checked(source['initializers'][name]),map_location=device,weights_only=False)['model'])
    opts={name:components.optimizer(m) for name,m in models.items()};scalers={name:torch.amp.GradScaler('cuda',init_scale=65536.,growth_factor=2.,backoff_factor=.5,growth_interval=2000) for name in models}
    edge_counts=np.zeros(len(graph['weight']),np.uint32);positive_counts=np.zeros(1000000,np.uint64);negative_counts=np.zeros(1000000,np.uint64)
    attempts={name:0 for name in models};skips={name:0 for name in models};chain='0'*64;cursor=0;records=[];observer_records=[];exports={};checkpoint_times=[]
    if spec.get('resume'):
        saved=torch.load(checked(spec['resume']),map_location='cpu',weights_only=False)
        if saved['scientific']!=spec['scientific'] or saved['source']!=bind(spec['source_result']):raise ValueError('M1 resume identity changed')
        for name in models:models[name].load_state_dict(saved['models'][name]);opts[name].load_state_dict(saved['optimizers'][name]);scalers[name].load_state_dict(saved['scalers'][name])
        cursor=saved['successful_updates'];attempts=saved['attempts'];skips=saved['skips'];chain=saved['event_chain'];edge_counts=saved['edge_counts'];positive_counts=saved['positive_counts'];negative_counts=saved['negative_counts'];records=saved['records'];observer_records=saved['observers'];exports=saved['exports']
        torch.set_rng_state(saved['cpu_rng']);torch.cuda.set_rng_state(saved['cuda_rng'])
    def state():
        return dict(models={k:clone_tree(m.state_dict()) for k,m in models.items()},optimizers={k:clone_tree(o.state_dict()) for k,o in opts.items()},
            scalers={k:copy.deepcopy(v.state_dict()) for k,v in scalers.items()},successful_updates=cursor,attempts=dict(attempts),skips=dict(skips),event_chain=chain,
            edge_counts=edge_counts,positive_counts=positive_counts,negative_counts=negative_counts,records=records,observers=observer_records,exports=exports,
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),scientific=spec['scientific'],source=bind(spec['source_result']),
            precision='body FP16AMP;postbodyFP32;geometry/lossFP64;canonicalFP32bodyeval',event_cursor=cursor)
    def save_checkpoint(final=False):
        begin=time.monotonic();atomic_torch_save(out/'retained/restart-latest.pt',state());checkpoint_times.append(dict(update=cursor,seconds=time.monotonic()-begin))
        write(out/'retained/trajectory.json',dict(records=records,observers=observer_records,checkpoint_seconds=checkpoint_times))
        write(out/'progress.json',dict(successful_updates_each=cursor,required_successful_updates_each=endpoint,attempts=attempts,skips=skips,event_chain=chain,
            elapsed_seconds=time.monotonic()-started,checkpoint=bind(out/'retained/restart-latest.pt'),complete=final))
    def panel_export(update):
        before=time.monotonic();record={}
        for name,model in models.items():
            folder=out/'retained'/name/f'u{update}';folder.mkdir(parents=True,exist_ok=True);model.eval()
            atomic_torch_save(folder/'model.pt',dict(model=clone_tree(model.state_dict()),successful_updates=update,scientific=spec['scientific'],source=bind(spec['source_result'])))
            y=np.empty((len(panel),3),np.float32);e=np.empty((len(panel),16),np.float32);v=np.empty((len(panel),16),np.float64);raw_values=np.empty((len(panel),32),np.float32)
            with torch.no_grad():
                for first in range(0,len(panel),4096):
                    count=min(4096,len(panel)-first);x=torch.zeros((4096,768),device=device);x[:count]=resident[torch.as_tensor(panel[first:first+count],device=device)]
                    with geometry.batch_checks():yy,ee,vv,ss,rr=model(x,body_amp=False)
                    y[first:first+count]=yy[:count].cpu().numpy();e[first:first+count]=ee[:count].float().cpu().numpy();v[first:first+count]=vv[:count].cpu().numpy();raw_values[first:first+count]=rr[:count].cpu().numpy()
            record[name]=dict(model=bind(folder/'model.pt'),root=save_array(folder/'calibration-root.npy',y),e=save_array(folder/'calibration-e.npy',e),v=save_array(folder/'calibration-v.npy',v),raw=save_array(folder/'calibration-raw.npy',raw_values),scalar=float(ss),positions=source['preparation_orders']['calibration-rows'])
            model.train()
        exports[str(update)]=record;write(out/'retained/exports.json',dict(exports=exports,elapsed_seconds=time.monotonic()-started))
        checkpoint_times.append(dict(update=update,panel_export_seconds=time.monotonic()-before))
    if cursor==0:panel_export(0);save_checkpoint()
    label=torch.cat((torch.ones(1638,device=device),torch.zeros(14746,device=device)))
    for update in range(cursor,endpoint):
        begin=time.monotonic();left,right,edge,integer_attempts=global_pack(update,graph['left'],graph['right'],threshold,alias,*key)
        event=pack_digest(update,left,right,ids,key);unique,inverse=np.unique(np.r_[left,right],return_inverse=True)
        x=resident[torch.as_tensor(unique,device=device)];a=torch.as_tensor(inverse[:16384],device=device);b=torch.as_tensor(inverse[16384:],device=device)
        report=(update+1)%256==0 or update+1 in (1,80776,161551)
        gradients=(update+1)%4096==0 or update+1 in (1,80776,161551)
        rec=dict(successful_update=update+1,event_sha256=event,arms={},integer_attempts=integer_attempts,unique_forward_rows=len(unique))
        for name,model in models.items():
            opt=opts[name];scaler=scalers[name];observed_gradients=None
            for retry in range(32):
                attempts[name]+=1;opt.zero_grad(set_to_none=True)
                for group in opt.param_groups:group['lr']=components.learning_rate(update,'global')
                with geometry.batch_checks():
                    overview,e,v,scalar,raw_values=model(x,body_amp=True);loss,parts=geometry.global_loss(overview,e,v,scalar,name,a,b,label)
                    if gradients:
                        parameters=tuple(model.body.parameters());observed_gradients={}
                        for part in ('display','hidden','scale_penalty'):
                            grads=torch.autograd.grad(parts[part],parameters,retain_graph=True,allow_unused=True)
                            norm=sum((g.detach().double().square().sum() for g in grads if g is not None),start=loss.new_tensor(0.))
                            observed_gradients[part]=dict(L2=float(norm.sqrt()),unused_tensors=sum(g is None for g in grads))
                    scaler.scale(loss).backward()
                scaler.unscale_(opt)
                if any(p.grad is None for p in model.parameters()):raise FloatingPointError('Missing M1 root gradient')
                valid=bool(torch.stack([torch.isfinite(p.grad).all() for p in model.parameters()]).all())
                scaler.step(opt);scaler.update()
                if valid:break
                skips[name]+=1
            else:raise FloatingPointError('M1 exceeded32 AMP replays on unchanged successful pack')
            with geometry.batch_checks():
                for p in model.parameters():geometry.finite(p,'postupdate parameter')
                for value in opt.state.values():
                    for vv in value.values():
                        if isinstance(vv,torch.Tensor):geometry.finite(vv,'postupdate Adam')
            if report:
                occurrence=torch.cat((a,b));rv=torch.linalg.vector_norm(raw_values[occurrence,16:].detach().double(),dim=1);cv=torch.linalg.vector_norm(v[occurrence].detach(),dim=1)
                safe=torch.where(rv==0,torch.ones_like(rv),rv);transverse=torch.where(rv==0,torch.ones_like(rv),4*torch.tanh(rv/4)/safe);radial=1-torch.tanh(rv/4).square()
                def dist(value):
                    z=value.detach().flatten();return dict(mean=float(z.mean()),p50=float(z.kthvalue(max(1,int(np.ceil(.5*len(z))))).values),p95=float(z.kthvalue(max(1,int(np.ceil(.95*len(z))))).values),p99=float(z.kthvalue(max(1,int(np.ceil(.99*len(z))))).values),maximum=float(z.max()))
                rec['arms'][name]=dict(loss=float(loss),display=float(parts['display']),hidden=float(parts['hidden']),scale_penalty=float(parts['scale_penalty']),scalar=float(scalar),amp_scale=scaler.get_scale(),
                    raw_radius=dist(rv),capped_radius=dist(cv),cap_occupancy_fraction=float((cv>=3.9).double().mean()),cap_radial_derivative=dist(radial),cap_transverse_derivative=dist(transverse),
                    factor_euclidean=dist(parts['distance_parts']['euclidean']),factor_second=dist(parts['distance_parts']['second_factor']))
            if gradients:observer_records.append(dict(successful_update=update+1,arm=name,encoder_loss_gradient_norms=observed_gradients))
            del overview,e,v,raw_values,loss,parts
        np.add.at(edge_counts,edge,1);np.add.at(positive_counts,left[:1638],1);np.add.at(positive_counts,right[:1638],1);np.add.at(negative_counts,left[1638:],1);np.add.at(negative_counts,right[1638:],1)
        chain=hashlib.sha256(bytes.fromhex(chain)+bytes.fromhex(event)).hexdigest();cursor=update+1
        # Every accepted digest is retained; detailed observations use fixed cadence.
        with (out/'retained/accepted-events.jsonl').open('a') as f:
            import json
            f.write(json.dumps(dict(update=cursor,event_sha256=event,chain=chain))+'\n')
        if report:rec['complete_step_seconds']=time.monotonic()-begin;records.append(rec)
        if cursor in (80776,endpoint):panel_export(cursor)
        if cursor%2048==0 or cursor in (80776,endpoint):save_checkpoint(cursor==endpoint)
        if stopping[0] or time.monotonic()-started>spec['seconds']-25:
            save_checkpoint();return dict(status='checkpointed',successful_updates_each=cursor,required_successful_updates_each=endpoint,checkpoint=bind(out/'retained/restart-latest.pt'),scope='Unfinished fits are not complete; safe original-clock continuation required.')
    exposure=dict(positive_endpoint_fraction=float((positive_counts>0).mean()),positive_edge_fraction=float((edge_counts>0).mean()),original_directed_edges=len(edge_counts),
        original_graph_weight=float(graph['weight'].astype(np.float64).sum()),seen_directed_weight=float(graph['weight'][edge_counts>0].astype(np.float64).sum()),
        positive_endpoint_counts=save_array(out/'retained/positive-endpoint-counts.npy',positive_counts),negative_endpoint_counts=save_array(out/'retained/negative-endpoint-counts.npy',negative_counts),edge_counts=save_array(out/'retained/edge-counts.npy',edge_counts))
    if spec.get('pilot'):
        prior=read(checked(spec['reference_result']))['result']
        def same(a,b):
            if isinstance(a,torch.Tensor):return torch.equal(a,b)
            if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
            if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
            return a==b
        for name in models:
            previous=torch.load(checked(prior['exports'][name]['restart']),map_location='cpu',weights_only=False)
            if not same(previous['model'],clone_tree(models[name].state_dict())) or not same(previous['optimizer'],clone_tree(opts[name].state_dict())) or not same(previous['amp'],scalers[name].state_dict()) or previous['event_chain']!=chain:
                raise AssertionError('Full-observer pilot changed64update M1 state: '+name)
    return dict(status='complete',successful_updates_each=cursor,pilot=bool(spec.get('pilot')),pilot_state_event_parity=True if spec.get('pilot') else None,attempts=attempts,skips=skips,event_chain=chain,exposure=exposure,exports=exports,scientific=spec['scientific'],source=bind(spec['source_result']),
        restart=bind(out/'retained/restart-latest.pt'),trajectory=bind(out/'retained/trajectory.json'),events=bind(out/'retained/accepted-events.jsonl'),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),scope='All three original161551successful root fits, LR323102, common accepted weighted events, fixedhalf/full outputs and original observers. Fourhead fits and completequality/serving/claims remain separate.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=train(spec,out,np,torch)
        write(out/'result.json',dict(status=result.pop('status'),result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
