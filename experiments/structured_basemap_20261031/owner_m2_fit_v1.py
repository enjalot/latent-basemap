"""Paired M2 C/A/U fitting with immutable shared events and retained heads."""
from pathlib import Path
import copy
import hashlib
import json
import os
import signal
import sys
import time
import traceback
from .durable_common import bind,checked,read,write


def run(spec,out,np,torch):
    from . import m2_components_v1 as components,m2_router_v1 as router
    from .owner_m2_events_v1 import event,words,tables
    from .philox_events_v1 import philox4x32
    from .owner_r4_assets_v1 import save_array
    from .owner_p1_training_v1 import atomic_torch_save
    source=read(spec['source_result'])['result'];books=read(spec['books_result'])['result'];stop=[False]
    signal.signal(signal.SIGTERM,lambda *args:stop.__setitem__(0,True))
    def array(b):return np.load(checked(b),allow_pickle=False)
    begun=time.monotonic();a=array(source['graph']['a']);b=array(source['graph']['b']);families=array(source['roles']['train']['families']);ids=array(source['roles']['train']['ids'])
    paths=array(books['routes']['RQ']['train']['paths']);codes=array(books['routes']['RQ']['train']['codes']).astype(np.int64);active=array(books['registries']['RQ']['active']);rho=array(books['rho']).astype(np.float32)
    if len(ids)!=1000000 or any(not active[lower:upper].any() for lower,upper in [(1,17),(17,273),(273,4369)]):raise ValueError('All registered levels need valid active tasks')
    stage={}
    for level in range(3):
        declared=books['eligible'][str(level+1)];stage[level]=(array(declared['edges']),array(declared['cdf']),*tables(paths[:,level]))
    host={name:array(books['normalized']['train'][name]) for name in ('h','yhat','root')}
    inputs={name:torch.as_tensor(v,device='cuda:0') for name,v in host.items()};inputs['codes']=torch.as_tensor(codes,device='cuda:0');rho_device=torch.as_tensor(rho,device='cuda:0');sigma=torch.tensor(books['statistics']['sigma'],dtype=torch.float32,device='cuda:0')
    models={name:model.to('cuda:0') for name,model in components.paired_heads(torch.as_tensor(active)).items()};opts={name:components.optimizer(model) for name,model in models.items()}
    positive=torch.arange(10240,device='cuda:0')<1024;level_tensors=[torch.full((20480,),level+1,dtype=torch.int64,device='cuda:0') for level in range(3)]
    constructors=dict(C='45->128SiLU->128SiLU->2 plus3x16x8tokens',A='IdenticalCAcore with independent activeprefix contexts',U='21->140SiLU->140SiLU->2',initialization='m2_components_v1 namedCPUgenerator42',source=spec['scientific'])
    atomic_torch_save(out/'retained/initializers.pt',dict(models={k:{n:v.detach().cpu().clone() for n,v in model.state_dict().items()} for k,model in models.items()},constructors=constructors))
    # Exact integer backend qualification is source/event validity, not a
    # scientific selection or a reason to discard a family if repaired.
    counters=torch.tensor([[0,0,0,0],[1,1023,10,0],[2**31,7,2,1],[65535,1023,1,9999]],dtype=torch.int64)
    expected=philox4x32(counters,(42,0)).numpy().astype(np.uint64)
    observed=np.asarray([words(*map(int,row)) for row in counters.numpy()],np.uint64)
    if not np.array_equal(expected,observed):raise ValueError('M2 native Philox differs from qualified integer reference')
    compile_started=time.monotonic();ei,cdf,postings,offsets,inverse=stage[0];event(2**31,a,b,ei,cdf,paths[:,0],postings,offsets,inverse);compile_seconds=time.monotonic()-compile_started
    prepare_seconds=time.monotonic()-begun;pilot=spec.get('fit_mode')=='pilot';target=spec.get('successful_updates',96 if pilot else 65536)
    if pilot and target>2048:raise ValueError('Original pilot horizon exceeded')
    if not pilot and target not in (16384,65536):raise ValueError('Prospectively costselected common endpoint required')
    edge_seen=np.zeros((3,len(a)),bool);vertex_counts=np.zeros((3,len(ids)),np.uint32);prefix_counts=np.zeros(4369,np.uint64)
    graph_keys=a.astype(np.int64)*1000000+b.astype(np.int64)
    # a<b and lexicographic a,b order were authenticated by the source producer.
    stats=dict(positive_events=0,negative_events=0,negative_attempts=0,known_positive_negatives=0,repeated_negative_occurrences_within_update=0,same_family_negative_occurrences=0)
    history=[];updates=0;chain='0'*64;started=time.monotonic();checkpoint_seconds=0.;exports={}
    if spec.get('resume'):
        state=torch.load(checked(spec['resume']),map_location='cpu',weights_only=False)
        if state['scientific']!=spec['scientific'] or state['target']!=target or state['pilot']!=pilot:raise ValueError('Resume identity or horizon changed')
        for name in models:models[name].load_state_dict(state['models'][name]);opts[name].load_state_dict(state['optimizers'][name])
        updates=state['updates'];chain=state['chain'];edge_seen=state['edge_seen'];vertex_counts=state['vertex_counts'];prefix_counts=state['prefix_counts'];stats=state['stats'];history=state['history']
    tape=(out/'retained/accepted-packs.sha256').open('xb',buffering=0)
    def checkpoint(label):
        nonlocal checkpoint_seconds
        t=time.monotonic();value=dict(models={name:{k:v.detach().cpu().clone() for k,v in model.state_dict().items()} for name,model in models.items()},optimizers={name:copy.deepcopy(opt.state_dict()) for name,opt in opts.items()},updates=updates,target=target,pilot=pilot,scientific=spec['scientific'],books=bind(spec['books_result']),chain=chain,edge_seen=edge_seen,vertex_counts=vertex_counts,prefix_counts=prefix_counts,stats=stats,history=history,next_event_cursor=updates)
        atomic_torch_save(out/'retained'/(label+'.pt'),value);checkpoint_seconds+=time.monotonic()-t
        progress=dict(successful_updates=updates,required_updates=target,elapsed_seconds=time.monotonic()-started,last=history[-1] if history else None,pid=os.getpid());write(out/'progress.json',progress);print(json.dumps(progress),flush=True)
    try:
        for update in range(updates,target):
            if stop[0]:checkpoint('latest');raise InterruptedError('All3M2heads safely checkpointed at same successful cursor')
            t=time.monotonic();level=update%3;ei,cdf,postings,offsets,inverse=stage[level];counter=update+(2**31 if pilot else 0)
            left,right,prefix,edges,attempts=event(counter,a,b,ei,cdf,paths[:,level],postings,offsets,inverse)
            digest=hashlib.sha256(left.tobytes()+right.tobytes()+prefix.tobytes()).digest()
            indices=torch.as_tensor(np.r_[left,right],device='cuda:0');rho_event=rho_device[torch.as_tensor(prefix,device='cuda:0')]
            values={k:v[indices] for k,v in inputs.items()};losses={};norms={}
            for name,model in models.items():
                opt=opts[name]
                for group in opt.param_groups:group['lr']=components.learning_rate(update)
                opt.zero_grad(set_to_none=True)
                coordinates=model(values['h'],values['yhat'],values['root'],values['codes'],level_tensors[level],sigma)
                loss,parts=components.objective(coordinates[:10240],coordinates[10240:],values['root'][:10240],values['root'][10240:],positive,rho_event)
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();losses[name]=float(loss);norms[name]=float(norm)
            torch.cuda.synchronize();updates=update+1;chain=hashlib.sha256(bytes.fromhex(chain)+digest).hexdigest();tape.write(digest)
            edge_seen[level,edges]=True;np.add.at(vertex_counts[level],left[:1024],1);np.add.at(vertex_counts[level],right[:1024],1);np.add.at(prefix_counts,prefix[:1024],1)
            low=np.minimum(left[1024:],right[1024:]);high=np.maximum(left[1024:],right[1024:]);negative_keys=low*1000000+high;where=np.searchsorted(graph_keys,negative_keys);legal=where<len(graph_keys);known=np.zeros(len(where),bool);known[legal]=graph_keys[where[legal]]==negative_keys[legal]
            stats['positive_events']+=1024;stats['negative_events']+=9216;stats['negative_attempts']+=int(attempts);stats['known_positive_negatives']+=int(known.sum());stats['repeated_negative_occurrences_within_update']+=len(negative_keys)-len(np.unique(left[1024:]*1000000+right[1024:]));stats['same_family_negative_occurrences']+=int((families[left[1024:]]==families[right[1024:]]).sum())
            seconds=time.monotonic()-t
            if pilot or updates<=16 or updates%1024==0:history.append(dict(update=updates,level=level+1,loss=losses,gradient_norm=norms,paired_step_seconds=seconds,learning_rate=opts['C'].param_groups[0]['lr']))
            if updates%2048==0 or updates==target:checkpoint('latest')
            if not pilot and updates in (16384,65536):
                checkpoint('checkpoint-u'+str(updates))
                for name,model in models.items():
                    p=out/'retained'/f'{name}-u{updates}.pt';atomic_torch_save(p,dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},arm=name,updates=updates,scientific=spec['scientific'],books=bind(spec['books_result'])));exports[f'{name}-u{updates}']=bind(p)
        if not all(all(bool(torch.isfinite(value).all()) for value in model.parameters()) for model in models.values()):raise FloatingPointError('Nonfinite saved M2 model')
        coordinates={};sample_codes=torch.as_tensor(codes[:128],device='cuda:0');selected,depth,_=router.selected_prefix(sample_codes,torch.as_tensor(active,device='cuda:0'),2)
        for name,model in models.items():
            p=out/'retained'/(name+'-model.pt');atomic_torch_save(p,dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},arm=name,updates=updates,scientific=spec['scientific'],books=bind(spec['books_result']),pilot=pilot));exports[name]=bind(p);out_y=host['root'][:128].copy()
            with torch.no_grad():
                for row in range(128):
                    if depth[row]>0:out_y[row]=model(inputs['h'][row:row+1],inputs['yhat'][row:row+1],inputs['root'][row:row+1],inputs['codes'][row:row+1],depth[row:row+1],sigma).cpu().numpy()[0]
            coordinates[name]=save_array(out/'retained'/(name+'-canonical-train-first128.npy'),out_y)
        exposures={}
        for level in range(3):
            eligible=stage[level][0];vertices=np.unique(np.r_[a[eligible],b[eligible]])
            exposures[str(level+1)]=dict(eligible_undirected_edges=len(eligible),distinct_edges_seen=int(edge_seen[level,eligible].sum()),eligible_positive_vertices=len(vertices),positive_vertices_seen=int((vertex_counts[level,vertices]>0).sum()),positive_vertex_fraction=float((vertex_counts[level,vertices]>0).mean()))
        cost_window=[r['paired_step_seconds'] for r in history if r['update']>min(16,target//2)]
        return dict(scientific=spec['scientific'],books=bind(spec['books_result']),successful_updates_each=updates,updates_each_required=target,pilot=pilot,exports=exports,canonical_training_coordinates=coordinates,history=history,exposures=exposures,statistics=stats,event_hash_chain=chain,accepted_tape=bind(out/'retained/accepted-packs.sha256'),latest=bind(out/'retained/latest.pt'),prepare_seconds=prepare_seconds,compile_seconds=compile_seconds,fit_seconds=time.monotonic()-started,checkpoint_seconds=checkpoint_seconds,paired_step_p90_seconds=float(np.quantile(cost_window,.9,method='higher')),trainable_parameters={name:sum(v.numel() for v in model.parameters()) for name,model in models.items()},event_backend_qualified=True,scope='Same accepted positive/negative tape for all3heads. Fullregistered65536cosine even forcostselected16384. No quality-basedcheckpointorheadselection; perqueryscoring/servingafterfit. Pilotstates neverproductioninitializers.')
    finally:tape.close()


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=run(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
