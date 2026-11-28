"""Saved-model M3 mechanism observations; no fitting or gate substitution."""
import math
import time


def distribution(values, np):
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = np.isfinite(x)
    result = dict(count=len(x), finite_count=int(finite.sum()))
    if not finite.all():
        result['summary'] = None
        return result
    result.update(mean=float(x.mean()), minimum=float(x.min()), maximum=float(x.max()),
        quantile_probabilities=[.01,.05,.1,.25,.5,.75,.9,.95,.99],
        quantiles=np.quantile(x,[.01,.05,.1,.25,.5,.75,.9,.95,.99]).tolist())
    return result


def covariance(values, np):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 2:
        x = x[:, None, :]
    centered = x-x.mean(axis=0, keepdims=True)
    cov = np.einsum('nsi,nsj->sij',centered,centered,optimize=True)/(len(x)-1)
    eigen = np.linalg.eigvalsh(cov).clip(0)
    total = eigen.sum(axis=1,keepdims=True)
    probability = np.divide(eigen,total,out=np.zeros_like(eigen),where=total!=0)
    logp = np.log(probability,out=np.zeros_like(probability),where=probability>0)
    effective = np.exp(-(probability*logp).sum(axis=1))
    effective[total[:,0]==0] = 0
    return dict(mean=x.mean(axis=0), covariance=cov, eigenvalues=eigen, effective_rank=effective)


def mechanism(model, source, np, torch):
    """Fixed4096 canonical forward; FP64 summaries of all8192 original rows."""
    from . import m3_components_fast_v5 as components
    collected = {k:[] for k in ('forcing','query','gates','final','coordinates','collapsed_coordinates')}
    observations = {k:[] for k in ('energy','mean_residual','range_violation','certificate','zero_step_coordinates')}
    radial_summaries, flux_summaries = [], []
    device = next(model.parameters()).device
    if source.shape != (8192,768):
        raise ValueError('Original8192 calibration diagnostic population required')
    model.eval()
    with torch.no_grad():
        for first in range(0,8192,4096):
            x = torch.from_numpy(np.array(source[first:first+4096],np.float32,copy=True)).to(device)
            with components.batch_checks():
                coordinates, inside = model(x,trunk_amp=False,return_internal=True)
            f,q,g,z = (inside[k] for k in ('forcing','query','gates','final'))
            collapsed = z.mean(dim=1,keepdim=True).expand_as(z)
            def decode(slots):
                joined = torch.cat((slots.flatten(1),q,inside['bypass']),dim=1)
                return model.common.decoder(joined)
            collapsed_y = decode(collapsed)
            for key,value in dict(forcing=f,query=q,gates=g,final=z,
                    coordinates=coordinates,collapsed_coordinates=collapsed_y).items():
                collected[key].append(value.cpu().numpy())
            if model.kind == 'O6':
                states = [f]
                for steps in range(1,7):
                    states.append(components.FiniteOperator.apply(f,g,model.left,model.right,model.incidence,steps))
                if not torch.equal(states[-1],z):
                    raise AssertionError('Observed six-step state differs from original forward')
                energies,means,ranges = [],[],[]
                for state in states:
                    point_energy,point_radial,point_flux = [],[],[]
                    for lo in range(0,len(x),512):
                        sf,ff,gg = state[lo:lo+512].double(),f[lo:lo+512].double(),g[lo:lo+512].double()
                        difference = sf[:,model.left]-sf[:,model.right]
                        squared = difference.square().sum(dim=-1)
                        root = torch.sqrt(1+squared/4)
                        potential = squared/(root+1)
                        point_energy.append((.5*(sf-ff).square().sum(dim=(1,2))+(2/32)*(gg*potential).sum(dim=1)).cpu().numpy())
                        radial = root.reciprocal()
                        point_radial.append(radial.cpu().numpy())
                        point_flux.append(((gg/48)*radial*torch.sqrt(squared)).cpu().numpy())
                    energies.append(np.concatenate(point_energy))
                    radial_summaries.append(distribution(np.concatenate(point_radial),np))
                    flux_summaries.append(distribution(np.concatenate(point_flux),np))
                    means.append((state.double().mean(dim=1)-f.double().mean(dim=1)).abs().amax(dim=1).cpu().numpy())
                    below = (f.amin(dim=1,keepdim=True)-state).clamp_min(0).amax(dim=(1,2))
                    above = (state-f.amax(dim=1,keepdim=True)).clamp_min(0).amax(dim=(1,2))
                    ranges.append(torch.maximum(below,above).cpu().numpy())
                observations['energy'].append(np.stack(energies,axis=1))
                observations['mean_residual'].append(np.stack(means,axis=1))
                observations['range_violation'].append(np.stack(ranges,axis=1))
                observations['certificate'].append((2*torch.linalg.vector_norm((states[-1]-states[-2]).double(),dim=(1,2))).cpu().numpy())
                observations['zero_step_coordinates'].append(decode(f).cpu().numpy())
                del states
    arrays = {key:np.concatenate(value) for key,value in collected.items()}
    for key,value in observations.items():
        if value: arrays[key] = np.concatenate(value)
    summaries = {}
    for key in ('forcing','final','query','gates'):
        c = covariance(arrays[key],np)
        for name,value in c.items(): arrays[key+'_'+name] = value
        summaries[key+'_effective_rank'] = distribution(c['effective_rank'],np)
        summaries[key+'_variance'] = distribution(np.diagonal(c['covariance'],axis1=-2,axis2=-1),np)
    summaries['collapsed_decoder_movement'] = distribution(np.linalg.norm(arrays['coordinates'].astype(np.float64)-arrays['collapsed_coordinates'],axis=1),np)
    if model.kind == 'O6':
        summaries.update(energy_by_step=[distribution(arrays['energy'][:,k],np) for k in range(7)],
            mean_residual=distribution(arrays['mean_residual'],np),range_violation=distribution(arrays['range_violation'],np),
            finite_certificate=distribution(arrays['certificate'],np),
            zero_step_decoder_movement=distribution(np.linalg.norm(arrays['coordinates'].astype(np.float64)-arrays['zero_step_coordinates'],axis=1),np),
            radial_by_canonical_chunk_then_step=radial_summaries,
            flux_norm_by_canonical_chunk_then_step=flux_summaries)
    return dict(arrays=arrays,summaries=summaries,rows=8192,
        scope='Canonical FP32 field observations on first8192 calibration. FP64 stable radial energy and summaries; no coordinate alignment or parameter update. Means, range, energy and certificate are mechanism observations, never utility gates.')


def objective_audit(trial, np, torch):
    """Eight original initial event packs, unchanged initial weights, four scales."""
    from torch.nn import functional as F
    from .p4_components_v1 import radial_probability
    captured = {}
    original_features,original_gates = trial.model.common.features,trial.model.common.gates
    def features(*args,**kwargs):
        value = original_features(*args,**kwargs)
        captured['forcing'],captured['query'],captured['bypass'] = value
        return value
    def gates(*args,**kwargs):
        value = original_gates(*args,**kwargs);captured['gates'] = value
        return value
    def decoder_input(module,args):captured['decoder_input'] = args[0]
    trial.model.common.features,trial.model.common.gates = features,gates
    hook = trial.model.common.decoder[0].register_forward_pre_hook(decoder_input)
    parameters = list(trial.model.named_parameters())
    results = []
    def norm(values):
        if any(v is None for v in values):return None
        if not all(bool(torch.isfinite(v).all()) for v in values):return None
        return math.sqrt(sum(float(v.double().square().sum()) for v in values))
    try:
        iter(trial.sampler)
        for pack in range(8):
            x,inverse,count,labels = next(trial.sampler)
            with trial.components.batch_checks():
                coordinates = trial.model(x,trunk_amp=True)
                watched = [captured[k] for k in ('forcing','query','gates','decoder_input')]
                for scale in (0.,.5,1.,2.):
                    left = coordinates[inverse[:count]]*scale
                    right = coordinates[inverse[count:]]*scale
                    positive = labels.bool()
                    loss,detail = trial.components.objective(left,right,positive)
                    gradients = torch.autograd.grad(loss*65536.,[p for _,p in parameters]+watched,
                        retain_graph=scale!=2.,allow_unused=True)
                    gradients = [None if g is None else g/65536. for g in gradients]
                    groups = {}
                    for (name,_),gradient in zip(parameters,gradients):
                        group = '.'.join(name.split('.')[:2]) if name.startswith('common.') else 'mixer'
                        groups.setdefault(group,[]).append(gradient)
                    with torch.no_grad():
                        probability,_ = radial_probability(left,right,length=1.)
                        raw = F.binary_cross_entropy(probability,labels.float(),reduction='none')
                        clipped = torch.where(positive,raw,4*torch.tanh(raw/4))
                        distance = torch.linalg.vector_norm(left-right,dim=1)
                        fog = (~positive)&(distance>=.1*detail['radius'])&(distance<=.4*detail['radius'])
                        weights = torch.where(positive,torch.ones_like(raw),torch.full_like(raw,.5**.75))+fog.float()
                        denominator = weights.sum()
                        terms = dict(positive=float(clipped[positive].sum()/denominator),
                            base_negative=float((clipped[~positive]*(.5**.75)).sum()/denominator),
                            fog_extra=float(clipped[fog].sum()/denominator))
                    slot = gradients[-1]
                    force = gradients[-4]
                    results.append(dict(pack=pack,coordinate_multiplier=scale,unique_rows=len(x),
                        pairs=count,loss=float(loss),radius=float(detail['radius']),fog_count=int(detail['fog_negative_count']),
                        terms=terms,parameter_gradient_norm=norm(gradients[:len(parameters)]),
                        group_gradient_norms={k:norm(v) for k,v in groups.items()},
                        forcing_slot_gradient_norms=None if force is None else [norm([force[:len(x),j]]) for j in range(32)],
                        final_slot_decoder_gradient_norms=None if slot is None else [norm([slot[:len(x),j*16:(j+1)*16]]) for j in range(32)],
                        finite_parameter_gradients=all(g is not None and bool(torch.isfinite(g).all()) for g in gradients[:len(parameters)])))
                    del gradients
            del coordinates,watched,x
            captured.clear()
    finally:
        hook.remove()
        trial.model.common.features,trial.model.common.gates = original_features,original_gates
    return dict(records=results,optimizer_updates=0,loss_scale=65536.,
        scope='Original first8 rank0 event packs at fixed initial weights, AMP trunk and FP32 objective. Multipliers are labeled diagnostics; no optimizer step. Nonfinite initial scaled gradients are reported rather than counted as training or silently dropped.')
