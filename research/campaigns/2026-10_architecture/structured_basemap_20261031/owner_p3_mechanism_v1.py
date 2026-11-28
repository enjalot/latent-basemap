"""Saved P3 finite-path energies, exact state derivatives and bounded source tangents."""
from pathlib import Path
import hashlib,sys,time,traceback
from .durable_common import bind,checked,read,write


def inspect(spec,out,np,torch):
    from . import p3_stable_field_v1 as model
    from .owner_r4_assets_v1 import save_array
    from .architecture_tail_profiles_v1 import distribution
    source=read(checked(spec['source_result']))['result'];data=read(checked(spec['evaluation_source']))['result'];fit=read(spec['fit_result'])['result'];projection=read(spec['projection_result'])['result'];device='cuda:0';begun=time.monotonic()
    def load(b):return np.load(checked(b),allow_pickle=False)
    proto=torch.from_numpy(load(source['source']['prototypes']));tau=torch.from_numpy(load(source['source']['temperatures']));models={};bindings={}
    if fit['successful_updates_each']!=163840 or not fit['complete']:raise ValueError('Original final pair required')
    for arm,m in zip(('L','S'),model.initial_pair(proto,tau)):
        b=fit['exports']['163840'][arm]['checkpoint'];saved=torch.load(checked(b),map_location='cpu',weights_only=False);m.load_state_dict(saved['raw']);m.eval().requires_grad_(False);m=m.to(device);models[arm]=m;bindings[arm]=b
    def fingerprint(m):
        h=hashlib.sha256()
        for key,value in m.state_dict().items():h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    before={a:fingerprint(m) for a,m in models.items()};values=torch.from_numpy(load(data['roles']['calibration']['canonical_parent'])).to(device);x=models['L'].common.prototypes[0].expand(4096,-1).clone();x[:128]=values
    with torch.no_grad(),model.batch_checks():
        final,details=models['L'](x,energies=True);static,_=models['S'](x);continued,cd=models['L'](x,intervention='continued',energies=True);clamped,kd=models['L'](x,intervention='clamp',energies=True)
    expected=projection['projections']['calibration']['states']
    for key,actual in [('L-u163840-ordinary-t6',final),('S-u163840-ordinary-tNone',static),('L-u163840-continued-t64',continued),('L-u163840-clamp-t6',clamped)]:
        if not np.array_equal(actual[:128].cpu().numpy(),load(expected[key])):raise ValueError('Mechanism canonical output differs from saved full-reference release')
    warm=details['warm'].double();locations=details['locations'].double();delta=details['delta'].double();weights=[v.double() for v in details['weights']];steps=details['steps'].double();state=warm;states=[state[:128].cpu().numpy()];jacobians=[];energies=[];ranges=[];timings=[]
    for step in range(6):
        begin=time.monotonic();leaf=state.detach().requires_grad_(True)
        with model.batch_checks():result=model.original.field_step(leaf,warm,locations,delta,weights[step//2],steps[step])
        derivatives=[]
        for coordinate in range(35):derivatives.append(torch.autograd.grad(result[:128,coordinate].sum(),leaf,retain_graph=coordinate<34)[0][:128].detach())
        jac=torch.stack(derivatives,dim=1);jacobians.append(jac.cpu().numpy());state=result.detach();states.append(state[:128].cpu().numpy());energies.append(np.column_stack([details['energies'][step][k][:128].cpu().numpy() for k in ('before','after')]))
        with torch.no_grad():
            displacement=state[:128,None,:]-locations[None];radius=torch.sqrt((displacement*displacement).sum(-1)+.05**2);residual=radius-delta[:128];ranges.append(residual.cpu().numpy())
        torch.cuda.synchronize();timings.append(time.monotonic()-begin);write(out/'progress.json',dict(completed_state_jacobians=step+1,total=6,elapsed_seconds=time.monotonic()-begun))
    if not torch.equal(state.float(),final):raise ValueError('Captured full4096 internal recurrence differs from canonical final state')
    jacobians=np.stack(jacobians);state_array=np.stack(states);energies=np.stack(energies);ranges=np.stack(ranges);spectra=np.linalg.svd(jacobians,compute_uv=False);mixed=np.linalg.svd(jacobians[:,:,32:,:32],compute_uv=False);largest=mixed[:,:,0];mixed_rank=np.sum(mixed>largest[:,:,None]*1e-6,axis=-1);mixed_rank[largest==0]=0
    arrays=dict(internal_states_fp64=state_array,state_jacobians_fp64=jacobians,state_singular_values=spectra,mixed_y_from_zeta_singular_values=mixed,mixed_rank_1em6=mixed_rank,within_level_before_after_energy=energies,range_residuals=ranges,query_ids=load(data['roles']['calibration']['ids']),query_families=load(data['roles']['calibration']['families']),continuation_same_final_level_energy=np.column_stack([cd['energies'][-1][k][:128].cpu().numpy() for k in ('before','after')]),canonical_final_L=final[:128].cpu().numpy(),canonical_final_S=static[:128].cpu().numpy(),canonical_clamp=clamped[:128].cpu().numpy(),canonical_continued=continued[:128].cpu().numpy())
    per_step=[]
    for step in range(6):
        difference=state_array[step+1]-state_array[step];per_step.append(dict(step=step+1,level=(16,64,128)[step//2],spectral_norm=distribution(spectra[step,:,0]),mixed_largest_singular=distribution(largest[step]),mixed_rank=distribution(mixed_rank[step]),mixed_zero_rows=int((largest[step]==0).sum()),state_change=distribution(np.linalg.norm(difference,axis=1)),display_change=distribution(np.linalg.norm(difference[:,32:],axis=1)),hidden_change=distribution(np.linalg.norm(difference[:,:32],axis=1)),energy_before=distribution(energies[step,:,0]),energy_after=distribution(energies[step,:,1]),energy_delta=distribution(energies[step,:,1]-energies[step,:,0]),positive_energy_deltas=int((energies[step,:,1]>energies[step,:,0]).sum()),radius=distribution(np.linalg.norm(state_array[step+1],axis=1)),range_residual_RMS=distribution(np.sqrt(np.mean(ranges[step]**2,axis=1)))))
    affinities={}
    for level,w in zip((16,64,128),weights):
        w=w[:128].cpu().numpy();arrays['affinity_'+str(level)]=w;affinities[str(level)]=dict(entropy=distribution(-np.sum(w*np.log(w),axis=1)),probability_sum=distribution(w.sum(1)),maximum_weight=distribution(w.max(1)),minimum_weight=distribution(w.min(1)))
    arrays['source_prototype_squared_distance']=model.source_distances(x[:128],models['L'].common.prototypes).detach().cpu().numpy()
    # The prototype audit uses the ordinary final release, not learned locations
    # as replacement outputs or an extra rank panel.
    with torch.no_grad():prototype_output=model.canonical(models['L'],models['L'].common.prototypes)
    discrepancy=prototype_output.double()-locations;arrays['prototype_output']=prototype_output.cpu().numpy();arrays['learned_locations']=locations.cpu().numpy();arrays['prototype_output_minus_location']=discrepancy.cpu().numpy()
    tangent_records={}
    for arm,m in models.items():
        gains=[];vectors=[]
        for axis in range(4):
            raw=values.double();direction=torch.zeros_like(raw);direction[:,axis]=1.;direction-=((direction*raw).sum(1)/(raw*raw).sum(1))[:,None]*raw;norm=torch.linalg.vector_norm(direction,dim=1);direction=torch.where((norm>0)[:,None],direction/torch.where(norm>0,norm,torch.ones_like(norm))[:,None],torch.zeros_like(direction));v=torch.zeros_like(x);v[:128]=direction.float()
            def function(inp):
                with model.batch_checks():return m(inp)[0]
            _,jvp=torch.autograd.functional.jvp(function,x,v,create_graph=False,strict=False);selected=jvp[:128].detach().cpu().numpy()
            if not np.isfinite(selected).all():raise FloatingPointError('Nonfinite original fixed source-tangent JVP')
            gains.append(np.column_stack([np.linalg.norm(selected.astype(np.float64),axis=1),np.linalg.norm(selected[:,:32].astype(np.float64),axis=1),np.linalg.norm(selected[:,32:].astype(np.float64),axis=1)]));vectors.append(selected)
        gains=np.stack(gains);arrays[arm+'_source_tangent_gains']=gains;arrays[arm+'_source_tangent_JVP']=np.stack(vectors);tangent_records[arm]=dict(gain_all=distribution(gains[:,:,0].ravel()),gain_hidden=distribution(gains[:,:,1].ravel()),gain_display=distribution(gains[:,:,2].ravel()),scope='Fourfixedcanonicalaxes0..3 projectedorthogonaltoeachactualsourcevector inFP64, unitnormalized, castFP32; full4096canonical-tileautogradJVP. Zero projected directionstayszero. Syntheticdirectionsat128originalcalibrationrows, notnewrealrecords or a worst-case Lipschitzbound.')
    after={a:fingerprint(m) for a,m in models.items()}
    if before!=after:raise ValueError('Saved mechanism observation mutated release tensors')
    saved={k:save_array(out/'retained'/(k+'.npy'),v) for k,v in arrays.items()}
    return dict(dataset=source['dataset'],models=bindings,fit=bind(spec['fit_result']),projection=bind(spec['projection_result']),evaluation_source=spec['evaluation_source'],arrays=saved,per_step=per_step,affinities=affinities,prototype_discrepancy=dict(full35=distribution(torch.linalg.vector_norm(discrepancy,dim=1).cpu().numpy()),hidden32=distribution(torch.linalg.vector_norm(discrepancy[:,:32],dim=1).cpu().numpy()),display3=distribution(torch.linalg.vector_norm(discrepancy[:,32:],dim=1).cpu().numpy())),source_tangents=tangent_records,within_level_interpretation='Sixseparatebefore/afterenergycomparisons; differentlevelsaredifferentobjectives. Continuationusesoneunchangedfinal-levelobjective; clampoffmanifold. No crosslevelmonotonicenergyclaim.',jacobian_scope='ActualFP64internalstates fromthecanonical4096tile; autograd35basisoutputVJPs perstep withwarm/source/locationsheldfixed, retainingall128calibrationrows. Mixed y←zeta block3x32 andrelative1e-6rank; finiteamplification isdiagnostic,notnewqualityveto.',canonical_matches_saved_release=True,release_state_unchanged=True,state_hashes=before,jacobian_step_seconds=timings,quality_gates_added=False,promotion='Not assessed.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=inspect(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
