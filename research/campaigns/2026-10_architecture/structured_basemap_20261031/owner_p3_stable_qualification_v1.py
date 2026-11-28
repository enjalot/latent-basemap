"""Prospective same-input numerical successor; old gate failures are preserved."""
from pathlib import Path
import copy
import hashlib
import math
import sys
import time
import traceback
import torch
from .durable_common import bind,checked,read,write


def native(device):
    from . import p3_qualification_v1 as fixture,p3_stable_field_v1 as fast
    old=fixture.model
    try:
        fixture.model=fast
        result=fixture.qualify(device)
        # Coincident/adjacent FP32 states expose cancellation in the norm
        # expansion; direct displacement remains the independent oracle.
        states=(torch.sin(torch.arange(8*35,device=device,dtype=torch.float32)*.173).reshape(8,35)*.25)
        locations=states.repeat(16,1).contiguous();delta=torch.full((8,128),.2,device=device)
        weight=torch.full((8,128),1/128,device=device);eta=torch.tensor(.75,device=device)
        fast.original._roundoff=[]
        actual=fast.field_step(states,states,locations,delta,weight,eta)
        expected=old.field_step(states,states,locations,delta,weight,eta)
        fixture.close(actual,expected,'Near-coincident algebraic field',rtol=1e-4,atol=2e-6)
        result['norm_expansion_witness']=dict(negative_roundoff_clamped=int(sum(int(v) for v in fast.original._roundoff)),
            forward_maximum_absolute_error=float((actual-expected).abs().max()),same_epsilon=True,no_state_projection=True)
        return result
    finally:fixture.model=old;fast.original._roundoff=None


def qualify(spec,out,np,torch):
    result=native(torch.device('cpu'));result['implementation']=spec['sources']['p3_stable_field_v1']
    return result


def reference_forward(model,x,distances,arm,reference):
    beta=reference.effective_beta(model.raw_beta);warm=reference.radial_conversion(model.common.trunk(x),8.)
    delta,weights=reference.source_features(distances,beta,model.common.temperatures)
    if arm=='L':
        loc,_,steps=model.effective();return reference.field_path(warm,loc,delta,weights,steps)[0]
    raw=reference.finite(warm+model.output(torch.nn.functional.silu(model.first(torch.cat((warm,delta,*weights),dim=1)))),'reference static')
    return reference.ball8(raw)


def measure(spec,out,np,torch):
    from torch.utils.checkpoint import checkpoint
    from . import p3_components_v1 as old,p3_stable_field_v1 as fast
    from .philox_events_v1 import P3Events
    from .p2_training_v4 import clone_tree
    from .p4_training_v5 import atomic_torch_save
    from .owner_r4_assets_v1 import save_array
    started=time.monotonic();source=read(checked(spec['source_result']))['result'];device=torch.device('cuda:0')
    fixture=native(device);write(out/'retained/native-cuda.json',fixture)
    def array(b):return np.load(checked(b),allow_pickle=False)
    proto=torch.from_numpy(array(source['source']['prototypes']));temperatures=torch.from_numpy(array(source['source']['temperatures']))
    initial_pair=fast.initial_pair(proto,temperatures);initial={arm:clone_tree(m.state_dict()) for arm,m in zip(('L','S'),initial_pair)}
    old_pair=old.initial_pair(proto,temperatures)
    for arm,model in zip(('L','S'),old_pair):
        if not all(torch.equal(v,initial[arm][k]) for k,v in model.state_dict().items()):raise ValueError('Original initializer bytes changed')
    atomic_torch_save(out/'retained/initializers.pt',dict(models=initial,source=spec['source_result'],implementation=spec['sources']['p3_stable_field_v1']))
    del old_pair,initial_pair
    edges={k:torch.from_numpy(array(b)).to(device) for k,b in source['graph_arrays'].items()};ids=torch.from_numpy(array(source['roles']['ids'])).to(device)
    events=P3Events(edges['left'],edges['right'],edges['weight'],rows=1000000,dataset_id={'openalex':0,'monet':1}[source['dataset']],identity=source['source_identity'])
    canonical=np.load(checked(source['canonical_input']),mmap_mode='r',allow_pickle=False);resident=torch.empty((1000000,768),dtype=torch.float32,device=device)
    for first in range(0,1000000,4096):resident[first:first+4096].copy_(torch.as_tensor(np.array(canonical[first:first+4096],copy=True),device=device))
    canonical._mmap.close();cache_start=time.monotonic();cache_record=read(checked(spec['source_cache_record']))
    if not cache_record['all_rows_exact'] or cache_record['source']!=spec['source_result']:raise ValueError('Frozen source-cache producer identity differs')
    cached_array=np.load(checked(cache_record['cache']),mmap_mode='r',allow_pickle=False)
    cache=torch.empty((1000000,128),device=device,dtype=torch.float32)
    for first in range(0,1000000,4096):cache[first:first+4096].copy_(torch.as_tensor(np.array(cached_array[first:first+4096],copy=True),device=device))
    cached_array._mmap.close();torch.cuda.synchronize();cache_seconds=time.monotonic()-cache_start
    write(out/'retained/source-cache.json',dict(reused=spec['source_cache_record'],all_rows_exact=True,source=spec['source_result'],seconds=cache_seconds))
    reuse_spec=read(checked(spec['reference_producer_spec']))
    if reuse_spec['source_result']!=spec['source_result'] or reuse_spec['sources']['p3_algebraic_v2']!=spec['sources']['p3_algebraic_v2']:raise ValueError('Reference readout implementation/source differs')
    reference_readouts={}
    for item in spec['reference_readouts']:
        value=array(item)
        if value.shape!=(4096,35) or value.dtype!=np.float32 or not np.isfinite(value).all():raise ValueError('Incomplete reference readout')
        reference_readouts[Path(item['path']).name]=item
    if len(reference_readouts)!=16:raise ValueError('Both old reference trajectories required')
    write(out/'retained/reference-reuse.json',dict(producer=spec['reference_producer_spec'],readouts=reference_readouts,missing_old_losses=None,missing_old_parameters=None,missing_old_Adam=None,missing_old_event_chain=None,reason='Not published by failed old qualifier; not repeated',comparison_limit='Oldreferencecoordinates usedalgebraicFP32field evaluator; currentcandidate usesFP64fieldcore. Anycoordinatecomparison mixestrainingandservingnumericchanges; noisolatedtrajectory/noiseenvelopeclaim.'))
    setup_seconds=time.monotonic()-started;diagnostic_seconds=[];checkpoint_seconds=[]
    snapshots={};rates={};precision=[];canonical_checks=[];trajectory={};candidate_restart=None

    def new_pair(implementation):
        pair=implementation.initial_pair(proto,temperatures);models={a:m.to(device) for a,m in zip(('L','S'),pair)}
        for arm,m in models.items():m.load_state_dict(initial[arm])
        return models,{a:implementation.optimizer(m) for a,m in models.items()}

    def pack_for(update):
        pack=events.events(update);unique,inverse=torch.unique(torch.cat((pack.left,pack.right)),sorted=True,return_inverse=True)
        return pack,unique,inverse[:16384],inverse[16384:]

    def evaluation(model,arm,x,distance,mode):
        if mode=='candidate':return fast.pair_loss,model(x,distances=distance)[0]
        tile=int(mode.replace('reference',''));chunks=[]
        for first in range(0,len(x),tile):
            xb=x[first:first+tile];db=distance[first:first+tile]
            chunks.append(checkpoint(lambda a,b:reference_forward(model,a,b,arm,old),xb,db,use_reentrant=False,preserve_rng_state=True))
        return old.pair_loss,torch.cat(chunks)

    def colocated_inner(models,update):
        pack,unique,a,b=pack_for(update);x=resident[unique];d=cache[unique];record=dict(event_index=update,state_updates=0 if update==0 else update+1,arms={})
        for arm,model in models.items():
            model.zero_grad(set_to_none=True)
            with fast.batch_checks():
                state=model(x,distances=d)[0];parts=fast.objective_parts(state,a,b,pack.targets);loss=(parts[0]+.5**.75*parts[1])+.1*(parts[2]+.5**.75*parts[3]);loss.backward()
            candidate_state=state.detach().clone();candidate_parts=torch.stack(parts).detach().clone();candidate_grad={k:p.grad.detach().clone() for k,p in model.named_parameters()}
            record['arms'][arm]={}
            from .p3_same_input_diagnostics_stable_v1 import field_decomposition,trunk_sensitivity,errors
            record['arms'][arm]['trunk_sensitivity']=trunk_sensitivity(model,x)
            if arm=='L':record['same_input_field']=field_decomposition(model,x,d)
            for mode in ('reference512','reference256'):
                reference=(old.initial_pair(proto,temperatures)[0 if arm=='L' else 1]).to(device);reference.load_state_dict(model.state_dict());reference.zero_grad(set_to_none=True)
                loss_function,state=evaluation(reference,arm,x,d,mode);loss=loss_function(state,a,b,pack.targets);loss.backward()
                allowed=2e-6+1e-4*state.detach().abs();difference=(candidate_state-state.detach()).abs();forward_ok=bool((difference<=allowed).all())
                delta=state[a]-state[b];reference_parts=[]
                for part in (delta[:,32:],delta[:,:32]):
                    squared=old.ordered_sum(part*part);eps=squared.new_tensor(1e-6)
                    values=torch.log1p(squared)-pack.targets*torch.log(1-eps)-(1-pack.targets)*torch.log(squared+eps)
                    reference_parts.extend((values[:1638].mean(),values[1638:].mean()))
                refparts=torch.stack(reference_parts).detach();objective_ok=bool(((candidate_parts-refparts).abs()<=4e-6+5e-5*refparts.abs()).all());gradients={};all_ok=True
                for name,p in reference.named_parameters():
                    if p.grad is None or not torch.isfinite(p.grad).all():raise FloatingPointError('Missing or nonfinite reference gradient '+arm+'/'+name)
                    actual=candidate_grad[name];expected=p.grad;error=actual-expected
                    norm=float(error.norm());linf=float(error.abs().max());scale=max(float(actual.norm()),float(expected.norm()));maxscale=max(float(actual.abs().max()),float(expected.abs().max()))
                    ok=norm<=1e-3*scale+2e-6*math.sqrt(p.numel()) and linf<=1e-3*maxscale+2e-6
                    gradients[name]=dict(l2_error=norm,linf_error=linf,l2_scale=scale,linf_scale=maxscale,passed=ok,candidate_zero=int((actual==0).sum()),reference_zero=int((expected==0).sum()));all_ok&=ok
                record['arms'][arm][mode]=dict(forward_passed=forward_ok,forward_max_absolute=float(difference.max()),objective_passed=objective_ok,gradient_passed=all_ok,gradients=gradients,hidden=errors(candidate_state[:,:32],state.detach()[:,:32]),display=errors(candidate_state[:,32:],state.detach()[:,32:]),candidate_components=candidate_parts.cpu().tolist(),reference_components=refparts.cpu().tolist())
                del reference,state,loss
            del candidate_state,candidate_parts,candidate_grad
        precision.append(record);write(out/'retained/precision.json',dict(checks=precision,fullmodel_cross_tile_forward_gradient='Descriptive under successor; historical thresholds unchanged'))
        if not record['same_input_field']['passed'] or any(not record['arms'][arm][mode]['objective_passed'] for arm in ('L','S') for mode in ('reference512','reference256')):raise FloatingPointError('Retained same-input field/objective hard gate failed; see complete precision record')

    def colocated(models,update):
        begun=time.monotonic()
        with torch.random.fork_rng(devices=[0]):
            copies={a:copy.deepcopy(m) for a,m in models.items()}
            colocated_inner(copies,update)
            del copies
        torch.cuda.synchronize();diagnostic_seconds.append(dict(event_index=update,seconds=time.monotonic()-begun))

    def state_save(models,opts,update,chain,counters):
        return dict(models={a:clone_tree(m.state_dict()) for a,m in models.items()},optimizers={a:clone_tree(o.state_dict()) for a,o in opts.items()},
            update=update,chain=chain,counters=clone_tree(counters),cpu_rng=torch.get_rng_state().clone(),cuda_rng=torch.cuda.get_rng_state().cpu().clone())

    def canonical_audit(models):
        probe=resident[:4097];sizes=(1,2,17,127,128,511,512,513,4095,4096,4097);checks=[]
        with torch.no_grad():
            for arm,model in models.items():
                model.eval();release=model.export_effective();dest=out/'retained'/f'{arm}-effective.pt';atomic_torch_save(dest,dict(effective=clone_tree(release.state_dict()),raw=clone_tree(model.state_dict()),arithmetic=spec['sources']['p3_stable_field_v1']))
                loaded=copy.deepcopy(release);loaded.load_state_dict(torch.load(dest,map_location=device,weights_only=False)['effective'])
                transforms=[('ordinary',None)] if arm=='S' else [('ordinary',None),('ordinary',0),('ordinary',2),('ordinary',4),('clamp',None),('continued',None)]
                for intervention,path_step in transforms:
                    expected=fast.canonical(model,probe,intervention=intervention,path_step=path_step)
                    observed=fast.canonical(loaded,probe,intervention=intervention,path_step=path_step)
                    if not torch.equal(expected,observed):raise ValueError('Raw/effective canonical coordinates differ')
                    for size in sizes:
                        positions=(torch.arange(size,device=device)*17)%len(probe);positions=positions.flip(0)
                        got=fast.canonical(loaded,probe[positions],intervention=intervention,path_step=path_step)
                        if not torch.equal(got,expected[positions]):raise ValueError('Canonical batch/reorder/duplicate identity changed')
                    checks.append(dict(arm=arm,intervention=intervention,path_step=path_step,sizes=list(sizes),passed=True))
                model.train();del release,loaded
        return checks

    # Reference trajectories are exact old operations with the byte-verified
    # frozen source cache. This removes redundant immutable dots only.
    for mode,updates in [('candidate',1024)]:
        impl=fast if mode=='candidate' else old;models,opts=new_pair(impl);chain='0'*64;records=[];readouts={}
        counters=dict(edge_rows=np.zeros(len(edges['left']),np.uint32),positive_left=np.zeros(1000000,np.uint32),positive_right=np.zeros(1000000,np.uint32),negative_anchor=np.zeros(1000000,np.uint32),negative_partner=np.zeros(1000000,np.uint32),forward_unique=np.zeros(1000000,np.uint32),endpoint_occurrences=np.zeros(1000000,np.uint32))
        if mode=='candidate':colocated(models,0)
        for update in range(updates):
            before=time.monotonic();pack,unique,a,b=pack_for(update);event=pack.digest(ids);x=resident[unique];distance=cache[unique];losses={};component_values={}
            for arm,model in models.items():
                opt=opts[arm];opt.zero_grad(set_to_none=True)
                for group in opt.param_groups:group['lr']=impl.learning_rate(update)
                with fast.batch_checks():
                    fn,state=evaluation(model,arm,x,distance,mode);parts=fast.objective_parts(state,a,b,pack.targets);loss=(parts[0]+.5**.75*parts[1])+.1*(parts[2]+.5**.75*parts[3]);loss.backward();component_values[arm]=torch.stack(parts).detach().cpu().tolist()
                    for p in model.parameters():
                        if p.grad is None:raise FloatingPointError('Missing P3 parameter gradient')
                        fast.finite(p.grad,'gradient')
                    opt.step()
                    for p in model.parameters():fast.finite(p,'poststep parameter')
                    for values in opt.state.values():
                        for value in values.values():
                            if isinstance(value,torch.Tensor):fast.finite(value,'poststep Adam')
                losses[arm]=float(loss);del state,loss
            edge=pack.positive_edge_rows.cpu().numpy();la=pack.left.cpu().numpy();rb=pack.right.cpu().numpy();u=unique.cpu().numpy()
            for key,index in [('edge_rows',edge),('positive_left',la[:1638]),('positive_right',rb[:1638]),('negative_anchor',la[1638:]),('negative_partner',rb[1638:]),('forward_unique',u),('endpoint_occurrences',np.r_[la,rb])]:np.add.at(counters[key],index,1)
            chain=hashlib.sha256(bytes.fromhex(chain)+bytes.fromhex(event)).hexdigest();torch.cuda.synchronize();records.append(dict(update=update+1,losses=losses,seconds=time.monotonic()-before,event_sha256=event,components=component_values))
            if update+1 in (1,10,50,100):
                with torch.no_grad():readouts[str(update+1)]={arm:save_array(out/'retained'/f'{mode}-{arm}-u{update+1}-training4096.npy',fast.canonical(_as_fast(model,arm,proto,temperatures,fast),resident[:4096]).cpu().numpy()) for arm,model in models.items()}
            if mode=='candidate' and update+1 in (64,100,1024):
                checkpoint_start=time.monotonic();saved=state_save(models,opts,update+1,chain,counters);atomic_torch_save(out/'retained'/f'candidate-u{update+1}.pt',saved);checkpoint_seconds.append(dict(update=update+1,seconds=time.monotonic()-checkpoint_start));del saved
                if update+1==64:candidate_restart=out/'retained/candidate-u64.pt'
                if update+1 in (100,1024):colocated(models,update)
            if (update+1)%16==0:
                write(out/'progress.json',dict(dataset=source['dataset'],mode=mode,successful_updates_each=update+1,elapsed_seconds=time.monotonic()-started))
                write(out/'retained/candidate-trajectory.json',dict(records=records,readouts=readouts,event_chain=chain,attempted_updates=update+1,successful_updates=update+1))
        trajectory[mode]=dict(readouts=readouts,records=records,event_chain=chain)
        if mode=='candidate':
            rates[mode]=max(sum(v['seconds'] for v in records[first:first+64])/64 for first in range(64,1024,64))
            canonical_checks=canonical_audit(models)
        del models,opts,counters;torch.cuda.empty_cache()
    # Restore an actual saved state into fresh models and replay36 updates.
    saved=torch.load(candidate_restart,map_location='cpu',weights_only=False);models,opts=new_pair(fast)
    for arm in models:models[arm].load_state_dict(saved['models'][arm]);opts[arm].load_state_dict(saved['optimizers'][arm])
    torch.set_rng_state(saved['cpu_rng']);torch.cuda.set_rng_state(saved['cuda_rng']);chain=saved['chain'];counters=saved['counters']
    for update in range(64,100):
        pack,unique,a,b=pack_for(update);event=pack.digest(ids)
        for arm,model in models.items():
            opt=opts[arm];opt.zero_grad(set_to_none=True)
            for group in opt.param_groups:group['lr']=fast.learning_rate(update)
            with fast.batch_checks():
                state=model(resident[unique],distances=cache[unique])[0];loss=fast.pair_loss(state,a,b,pack.targets);loss.backward()
                for p in model.parameters():fast.finite(p.grad,'resumed gradient')
                opt.step()
                for p in model.parameters():fast.finite(p,'resumed poststep')
                for values in opt.state.values():
                    for v in values.values():
                        if isinstance(v,torch.Tensor):fast.finite(v,'resumed Adam')
        la=pack.left.cpu().numpy();rb=pack.right.cpu().numpy()
        for key,index in [('edge_rows',pack.positive_edge_rows.cpu().numpy()),('positive_left',la[:1638]),('positive_right',rb[:1638]),('negative_anchor',la[1638:]),('negative_partner',rb[1638:]),('forward_unique',unique.cpu().numpy()),('endpoint_occurrences',np.r_[la,rb])]:np.add.at(counters[key],index,1)
        chain=hashlib.sha256(bytes.fromhex(chain)+bytes.fromhex(event)).hexdigest()
    expected=torch.load(out/'retained/candidate-u100.pt',map_location='cpu',weights_only=False)
    observed=state_save(models,opts,100,chain,counters)
    def same(a,b):
        if isinstance(a,torch.Tensor):return torch.equal(a,b)
        if isinstance(a,np.ndarray):return np.array_equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
        if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
        return a==b
    if not same({k:observed[k] for k in ('models','optimizers','chain','counters','cpu_rng','cuda_rng')},{k:expected[k] for k in ('models','optimizers','chain','counters','cpu_rng','cuda_rng')}):raise ValueError('New arithmetic exact64to100 restart changed state/exposure/RNG')
    write(out/'retained/trajectories.json',trajectory)
    return dict(dataset=source['dataset'],native=fixture,source_cache_reuse_load_seconds=cache_seconds,cache_all_rows_byte_equal_verified_by_bound_producer=True,precision=precision,
        canonical_checks=canonical_checks,exact_restart64to100=True,candidate_updates=1024,reference_updates_each_reused=100,reference_updates_new=0,resumed_updates=36,setup_seconds=setup_seconds,diagnostic_seconds=diagnostic_seconds,checkpoint_seconds=checkpoint_seconds,
        candidate_worst_steady64_seconds=rates['candidate'],full163840_pair_variable_forecast_seconds=1.25*163840*rates['candidate'],
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),trajectories=bind(out/'retained/trajectories.json'),
        fresh_process_serving_pending=True,numerical_successor=spec['numerical_successor'],trajectory_summary_pending=True,
        scope='Training-only numerical/cost evidence; no source retrieval effect or confidence/noise-envelope claim. Bothdatasets/fullscoring forecast and production remain distinct obligations. Freshprocess serving and retained trajectory sensitivity summary are separate saved-artifact consumers.')


def _as_fast(model,arm,proto,temperatures,fast):
    with torch.random.fork_rng(devices=[]):
        replacement=fast.initial_pair(proto,temperatures)[0 if arm=='L' else 1].to(next(model.parameters()).device)
    replacement.load_state_dict(model.state_dict());replacement.eval();return replacement


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=globals()[spec['operation']](spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
