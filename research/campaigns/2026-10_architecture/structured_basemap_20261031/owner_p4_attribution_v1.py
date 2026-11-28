"""Bounded saved-checkpoint derivative attribution; no training or new population."""
from pathlib import Path
import gc, math, signal, sys, time, traceback
from .durable_common import bind,checked,read,write


def observe(spec,out,np,torch):
    from . import p4_model_assets_v2 as assets,p4_components_v1 as components
    from .p1_model_assets_v2 import load_exact_state
    from .p4_training_v5 import tree_digest
    from .p1_pipeline_v1 import clamp_known_import_effects
    from .owner_r4_assets_v1 import save_array
    science=read(checked(spec['scientific']));fit=read(checked(spec['fit_result']))['result'];prep=read(checked(spec['preparation']));events=read(checked(spec['frozen_events']));cache=read(checked(spec['source_cache']))['result']
    packs=torch.load(checked(events['diagnostic_packs']),map_location='cpu',weights_only=False)
    if tree_digest(packs)!=events['diagnostic_pack_state_sha256']:raise ValueError('Original diagnostic pack identity differs')
    pack=packs[0];del packs
    if pack['number']!=0:raise ValueError('Only original first pack allowed')
    cpu_start=time.process_time();started=time.monotonic();stop=[False];signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True))
    canonical=cache['canonical']['train_A_1000000']
    if canonical['canonical_bytes_sha256']!=prep['source']['canonical_sha256']:raise ValueError('Inherited canonical source differs')
    ids=np.load(checked(cache['roles']['train_A_1000000']['ids']),allow_pickle=False)
    for key in ('left','right'):
        if not np.array_equal(ids[pack[key].numpy()],pack[key+'_ids'].numpy()):raise ValueError('Pack support identity differs')
    pos,inverse=torch.unique(torch.cat((torch.arange(16),pack['left'],pack['right'])),sorted=True,return_inverse=True);first16=inverse[:16];lhs=inverse[16:16+16384];rhs=inverse[16+16384:]
    mm=np.load(checked(canonical),mmap_mode='r',allow_pickle=False);x=torch.from_numpy(np.array(mm[pos.numpy()],dtype=np.float32,copy=True));mm._mmap.close();del mm
    parent,parent_record=assets.parent(science['parent'],expected_roles=science['source_identity']['roles'],device='cpu');guard,_=clamp_known_import_effects()
    yparts=[];hparts=[]
    with torch.no_grad():
        for start in range(0,len(x),4096):
            block=x[start:start+4096];padded=torch.zeros((4096,768));padded[:len(block)]=block;y,h=parent(padded);yparts.append(y[:len(block)].clone());hparts.append(h[:len(block)].clone())
    y0=torch.cat(yparts);h=torch.cat(hparts);del parent,yparts,hparts
    observer=torch.load(checked(fit['residual']['observer']),map_location='cpu',weights_only=False)
    def summary(value):
        a=np.asarray(value,dtype=np.float64).reshape(-1)
        if not np.isfinite(a).all():raise FloatingPointError('Nonfinite derivative attribution')
        v=np.sort(a);return dict(count=len(a),zero=int((a==0).sum()),negative=int((a<0).sum()),positive=int((a>0).sum()),mean=float(a.mean()),rms=float(np.sqrt(np.mean(a*a))),quantiles={str(q):float(v[min(len(v)-1,max(0,math.ceil(q*len(v))-1))]) for q in (0,.5,.95,1)})
    records=[]
    for u in (0,80000,161551):
        for arm in ('J','C','R_HX'):
            if stop[0] or time.process_time()-cpu_start>100 or time.monotonic()-started>spec['seconds']-15:
                return dict(complete=False,records=records,required_loads=9,reason='Bounded diagnostic stopped; missing observations remain unresolved')
            checkpoint=fit['exports'][f'{arm}-u{u}.pt'];saved=torch.load(checked(checkpoint),map_location='cpu',weights_only=False)
            if (saved['arm'],saved['successful_updates'],saved['stage'],saved['mode'])!=(arm,u,'residual','production'):raise ValueError('Original full production export required')
            rng=torch.get_rng_state().clone();model=assets.construct(arm,saved['radius']);load_exact_state(model,saved['model']);model.eval().requires_grad_(False);torch.set_rng_state(rng)
            before=tree_digest(model.state_dict());native=observer['checkpoints'][str(u)]['arms'][arm];matrices=[];coordinate=[];raw_rows=[];tanh_derivatives=[]
            for row in first16.tolist():
                with torch.no_grad():v=model.latent(x[row:row+1],h[row:row+1]) if arm in ('J','C') else model.features(x[row:row+1],h[row:row+1])
                interface=v.detach().clone().requires_grad_(True)
                y,raw=model.decode(y0[row:row+1],interface) if arm in ('J','C') else model.display(y0[row:row+1],interface)
                jt=torch.stack([torch.autograd.grad(raw[0,k],interface,retain_graph=True)[0][0] for k in range(3)])
                jy=torch.stack([torch.autograd.grad(y[0,k],interface,retain_graph=True)[0][0] for k in range(3)])
                factor=torch.autograd.grad(torch.tanh(raw).sum(),raw,retain_graph=False)[0]
                matrices.append((jt.detach().numpy(),jy.detach().numpy()));coordinate.append(y.detach().numpy()[0]);raw_rows.append(raw.detach().numpy()[0]);tanh_derivatives.append(factor.detach().numpy()[0])
            # One original fixed pack. Parameters stay frozen; C is reconnected only
            # in this observation, and the native179D bypass is kept for R_HX.
            with torch.no_grad():v=model.latent(x,h) if arm in ('J','C') else model.features(x,h)
            interface=v.detach().requires_grad_(True)
            yy,tt=model.decode(y0,interface) if arm in ('J','C') else model.display(y0,interface)
            loss,_=components.pair_loss(yy,lhs,rhs,pack['labels'],length=1.)
            gy,gt,gi=torch.autograd.grad(loss,(yy,tt,interface),retain_graph=False)
            array_records={};jt=np.stack([a for a,b in matrices]);jy=np.stack([b for a,b in matrices]);raw=np.stack(raw_rows);factor=np.stack(tanh_derivatives);coords=np.stack(coordinate);displacement=coords.astype(np.float64)-y0[first16].numpy().astype(np.float64)
            for key,value in dict(pre_tanh_jacobian=jt,post_tanh_jacobian=jy,native_tanh_derivative=factor,CPU_raw_T=raw,CPU_coordinates=coords,CPU_displacement=displacement,pack_dloss_dY=gy.numpy(),pack_dloss_dT=gt.numpy(),pack_dloss_dinterface=gi.numpy()).items():array_records[key]=save_array(out/'retained'/f'{arm}-u{u}-{key}.npy',value)
            gpu_raw=native['raw_T'][:16].numpy();gpu_coordinates=native['coordinates'][:16].numpy()
            record=dict(arm=arm,checkpoint=u,model=checkpoint,interface='code32 reconnected observation only' if arm in ('J','C') else 'native direct179',rows=16,pack=0,pack_events=16384,unique_source_rows=len(pos),pre_tanh_frobenius=summary(np.linalg.norm(jt.astype(np.float64),axis=(1,2))),post_tanh_frobenius=summary(np.linalg.norm(jy.astype(np.float64),axis=(1,2))),tanh_derivative=summary(factor),raw_T=summary(raw),loss=float(loss),dLoss_dY=summary(gy.numpy()),dLoss_dT=summary(gt.numpy()),dLoss_dinterface=summary(gi.numpy()),signed_displacement_mean=displacement.mean(0).tolist(),signed_displacement_range=np.ptp(displacement,axis=0).tolist(),signed_displacement_variance=np.var(displacement,axis=0).tolist(),CPU_vs_saved_GPU=dict(raw_T_max_abs=float(np.max(np.abs(raw.astype(np.float64)-gpu_raw))),coordinates_max_abs=float(np.max(np.abs(coords.astype(np.float64)-gpu_coordinates)))),arrays=array_records)
            after=tree_digest(model.state_dict())
            if before!=after or not torch.equal(rng,torch.get_rng_state()) or any(p.grad is not None for p in model.parameters()):raise ValueError('Read-only attribution contaminated state')
            record['state_and_rng_invariant']=True;records.append(record);write(out/'progress.json',dict(completed=len(records),records=records,CPU_seconds=time.process_time()-cpu_start));del model,saved,interface,v,yy,tt,loss,gy,gt,gi;gc.collect()
    return dict(complete=True,records=records,required_loads=9,source=spec['source_cache'],frozen_events=spec['frozen_events'],review=spec['independent_review'],parent=parent_record,scope='FP32 CPU native-module attribution on frozen training/calibration population; CPU/GPU differences reported, not a claim of bitwise production recomputation. Full GPU training observer remains authoritative for native GPU gradients. C reconnection diagnostic only; no optimizer/fit/recipe/new data. Exact onset and causal training history unresolved.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=observe(spec,out,np,torch);write(out/'result.json',dict(status='complete' if result['complete'] else 'checkpointed',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
