"""Full original P3 L/S fits under the qualified FP64-field numerical successor.

Execution v2 retains exposure histograms at both registered checkpoints.
Production starts from fresh named initializers. Saved-model consumers perform
retrieval, interventions, serving and mechanism analyses independently.
"""
from pathlib import Path
import hashlib,json,signal,sys,time,traceback
from .durable_common import bind,checked,read,write


def train(spec,out,np,torch):
    from . import p3_stable_field_v1 as model
    from .philox_events_v1 import P3Events
    from .p2_training_v4 import clone_tree
    from .p4_training_v5 import atomic_torch_save
    from .owner_r4_assets_v1 import save_array
    started=time.monotonic();device=torch.device('cuda:0');source=read(checked(spec['source_result']))['result'];qualification=read(checked(spec['qualification']))
    if qualification['status']!='complete' or not qualification['result']['exact_restart64to100']:raise ValueError('Qualified numerical successor required')
    def array(b):return np.load(checked(b),allow_pickle=False)
    proto=torch.from_numpy(array(source['source']['prototypes']));temperatures=torch.from_numpy(array(source['source']['temperatures']));pair=model.initial_pair(proto,temperatures);models={a:m.to(device) for a,m in zip(('L','S'),pair)};opts={a:model.optimizer(m) for a,m in models.items()}
    initial={a:clone_tree(m.state_dict()) for a,m in models.items()};oldinit=torch.load(checked(spec['qualified_initializers']),map_location='cpu',weights_only=False)['models']
    if not all(torch.equal(v,oldinit[a][k]) for a,d in initial.items() for k,v in d.items()):raise ValueError('Fresh original initializer bytes differ')
    atomic_torch_save(out/'retained/initializers.pt',dict(models=initial,source=spec['source_result'],implementation=spec['sources']['p3_stable_field_v1']));del oldinit,initial,pair
    edges={k:torch.from_numpy(array(b)).to(device) for k,b in source['graph_arrays'].items()};ids=torch.from_numpy(array(source['roles']['ids'])).to(device)
    events=P3Events(edges['left'],edges['right'],edges['weight'],rows=1000000,dataset_id={'openalex':0,'monet':1}[source['dataset']],identity=source['source_identity'])
    def resident(binding,width):
        values=np.load(checked(binding),mmap_mode='r',allow_pickle=False);result=torch.empty((1000000,width),device=device,dtype=torch.float32)
        if values.shape!=(1000000,width):raise ValueError('Complete fixed training cache required')
        for first in range(0,1000000,4096):result[first:first+4096].copy_(torch.as_tensor(np.array(values[first:first+4096],copy=True),device=device))
        values._mmap.close();return result
    x=resident(source['canonical_input'],768);cache_record=read(checked(spec['source_cache_record']))
    if not cache_record['all_rows_exact'] or cache_record['source']!=spec['source_result']:raise ValueError('Frozen source-cache identity differs')
    distance=resident(cache_record['cache'],128);counters={k:np.zeros(n,np.uint32) for k,n in [('edge_rows',len(edges['left'])),('positive_left',1000000),('positive_right',1000000),('negative_anchor',1000000),('negative_partner',1000000),('forward_unique',1000000),('endpoint_occurrences',1000000)]}
    chain='0'*64;update=0;attempted=0;exports={};history=[];checkpoints=[];stop=[False];signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True));required=163840
    def state():
        return dict(models={a:clone_tree(m.state_dict()) for a,m in models.items()},optimizers={a:clone_tree(o.state_dict()) for a,o in opts.items()},update=update,attempted_updates=attempted,chain=chain,counters=clone_tree(counters),cpu_rng=torch.get_rng_state().clone(),cuda_rng=torch.cuda.get_rng_state().cpu().clone(),source=spec['source_result'],implementation=spec['sources']['p3_stable_field_v1'],exports=exports,history=history)
    if spec.get('resume'):
        saved=torch.load(checked(spec['resume']),map_location='cpu',weights_only=False)
        if saved['source']!=spec['source_result'] or saved['implementation']!=spec['sources']['p3_stable_field_v1']:raise ValueError('Resume producer/arithmetic differs')
        for a in models:models[a].load_state_dict(saved['models'][a]);opts[a].load_state_dict(saved['optimizers'][a])
        update=saved['update'];attempted=saved['attempted_updates'];chain=saved['chain'];counters=saved['counters'];exports=saved['exports'];history=saved['history'];torch.set_rng_state(saved['cpu_rng']);torch.cuda.set_rng_state(saved['cuda_rng']);del saved
    def checkpoint():
        t=time.monotonic();atomic_torch_save(out/'retained/restart-latest.pt',state());checkpoints.append(dict(update=update,seconds=time.monotonic()-t));write(out/'progress.json',dict(dataset=source['dataset'],successful_updates_each=update,required_successful_updates_each=required,attempts_each=attempted,skipped_updates=0,event_chain=chain,elapsed_seconds=time.monotonic()-started,checkpoint=bind(out/'retained/restart-latest.pt'),complete=update==required))
    def export():
        result={}
        with torch.no_grad():
            for a,m in models.items():
                m.eval();release=m.export_effective();p=out/'retained'/f'{a}-u{update}.pt';atomic_torch_save(p,dict(raw=clone_tree(m.state_dict()),effective=clone_tree(release.state_dict()),update=update,event_chain=chain,source=spec['source_result'],implementation=spec['sources']['p3_stable_field_v1']));coords=model.canonical(m,x[:4096]).cpu().numpy();result[a]=dict(checkpoint=bind(p),training4096=save_array(out/'retained'/f'{a}-u{update}-training4096.npy',coords));m.train();del release
        if update in (81920,163840):
            exposure_at_checkpoint={k:save_array(out/'retained'/f'exposure-u{update}-{k}.npy',v) for k,v in counters.items()}
            write(out/'retained'/f'exposure-u{update}.json',dict(update=update,attempted=attempted,event_chain=chain,arrays=exposure_at_checkpoint,scope='Exact accepted-event counters at registered checkpoint, before subsequent updates. Both arms share original ordered events.'))
            result['exposure']=bind(out/'retained'/f'exposure-u{update}.json')
        exports[str(update)]=result
    if update==0:export()
    log=out/'retained/accepted-events.jsonl'
    with open(log,'a',buffering=1) as tape:
        while update<required:
            if stop[0] or time.monotonic()-started>spec['seconds']-25:checkpoint();break
            before=time.monotonic();attempted+=1;pack=events.events(update);unique,inverse=torch.unique(torch.cat((pack.left,pack.right)),sorted=True,return_inverse=True);a,b=inverse[:16384],inverse[16384:];event=pack.digest(ids);values=x[unique];dist=distance[unique];losses={};parts_record={}
            for arm,m in models.items():
                opt=opts[arm];opt.zero_grad(set_to_none=True)
                for group in opt.param_groups:group['lr']=model.learning_rate(update)
                with model.batch_checks():
                    states,_=m(values,distances=dist);parts=model.objective_parts(states,a,b,pack.targets);loss=(parts[0]+.5**.75*parts[1])+.1*(parts[2]+.5**.75*parts[3]);loss.backward()
                    for p in m.parameters():
                        if p.grad is None:raise FloatingPointError('Missing P3 gradient')
                        model.finite(p.grad,'gradient')
                    opt.step()
                    for p in m.parameters():model.finite(p,'poststep parameter')
                    for record in opt.state.values():
                        for v in record.values():
                            if isinstance(v,torch.Tensor):model.finite(v,'poststep Adam')
                losses[arm]=float(loss);parts_record[arm]=torch.stack(parts).detach().cpu().tolist();del states,loss,parts
            la=pack.left.cpu().numpy();rb=pack.right.cpu().numpy()
            for key,index in [('edge_rows',pack.positive_edge_rows.cpu().numpy()),('positive_left',la[:1638]),('positive_right',rb[:1638]),('negative_anchor',la[1638:]),('negative_partner',rb[1638:]),('forward_unique',unique.cpu().numpy()),('endpoint_occurrences',np.r_[la,rb])]:np.add.at(counters[key],index,1)
            chain=hashlib.sha256(bytes.fromhex(chain)+bytes.fromhex(event)).hexdigest();update+=1;torch.cuda.synchronize();elapsed=time.monotonic()-before
            tape.write(json.dumps(dict(update=update,event_sha256=event,chain=chain,losses=losses,seconds=elapsed),separators=(',',':'))+'\n')
            if update==1 or update%256==0:
                scalar={arm:dict(beta=float(model.effective_beta(m.raw_beta))) for arm,m in models.items()};scalar['L']['steps']=models['L'].effective()[2].detach().cpu().tolist();history.append(dict(update=update,losses=losses,components=parts_record,scalars=scalar,step_seconds=elapsed));write(out/'retained/trajectory.json',dict(records=history))
            if update==1024 and not spec.get('resume'):
                expected=torch.load(checked(spec['qualified_checkpoint1024']),map_location='cpu',weights_only=False)
                def same(v,w):
                    if isinstance(v,torch.Tensor):return torch.equal(v,w)
                    if isinstance(v,np.ndarray):return np.array_equal(v,w)
                    if isinstance(v,dict):return v.keys()==w.keys() and all(same(v[k],w[k]) for k in v)
                    if isinstance(v,(list,tuple)):return len(v)==len(w) and all(same(j,k) for j,k in zip(v,w))
                    return v==w
                observed=state();keys=('models','optimizers','counters','chain')
                if not all(same(observed[k],expected[k]) for k in keys):raise ValueError('Production prefix differs from qualified model/Adam/events/exposure')
                write(out/'retained/qualified-prefix-parity.json',dict(successful_updates=1024,model_optimizer_counters_event_chain_exact=True,scope='Actual committed full-production prefix. Different observer RNG consumption is not a trajectory claim; canonical model contains no dropout.'))
                del observed,expected
            if update in (81920,163840):export()
            if update%2048==0 or update==required:checkpoint()
    del values,dist
    if update<required:return dict(complete=False,successful_updates_each=update,required_successful_updates_each=required,resume=bind(out/'retained/restart-latest.pt'),exports=exports,scope='Safely checkpointed; full original endpoint remains required. No scientific rejection.')
    exposure={k:save_array(out/'retained'/f'exposure-{k}.npy',v) for k,v in counters.items()};weight=edges['weight'].cpu().numpy().astype(np.float64);seen=counters['edge_rows']>0
    return dict(complete=True,dataset=source['dataset'],successful_updates_each=update,attempted_updates_each=attempted,skipped_updates=0,replayed_updates=0,LR_horizon=650874,event_chain=chain,event_tape=bind(log),exports=exports,restart=bind(out/'retained/restart-latest.pt'),exposure=exposure,directed_edge_rows=len(weight),seen_directed_rows=int(seen.sum()),seen_edge_weight_fraction=float(weight[seen].sum()/weight.sum()),positive_endpoint_occurrences=int(counters['positive_left'].sum()+counters['positive_right'].sum()),negative_endpoint_occurrences=int(counters['negative_anchor'].sum()+counters['negative_partner'].sum()),checkpoint_timings=checkpoints,source=spec['source_result'],qualification=spec['qualification'],peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),scope='Both originalfreshL/S163840fitsand81920checkpoints complete. Saved-artifact fullreferencequality, prototype responsibility, mechanism, collision andserving consumers remain required.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=train(spec,out,np,torch);write(out/'result.json',dict(status='complete' if result['complete'] else 'checkpointed',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
