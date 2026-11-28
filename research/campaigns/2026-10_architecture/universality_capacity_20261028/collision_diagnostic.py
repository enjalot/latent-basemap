"""Bounded unchanged-weight precision and activation diagnosis of exact collisions."""
from .common import *
from .jobs import spec,enqueue
from . import sources,main_fits,projections_v2
import numpy as np
import sys,time,gc

REG=ROOT/'registrations/U2-coordinate-collision-diagnostic-v1.json'


def census(z,ids):
    z=np.asarray(z).copy();assert z.ndim==2 and np.isfinite(z).all();z[z==0]=0
    unique,inv,counts=np.unique(z,axis=0,return_inverse=True,return_counts=True)
    group=int(np.argmax(counts));largest=np.flatnonzero(inv==group) if counts[group]>1 else np.empty(0,np.int64)
    largest=largest[np.argsort(ids[largest],kind='stable')][:512]
    other=np.flatnonzero((counts[inv]>1)&(inv!=group));other=other[np.argsort(ids[other],kind='stable')][:64]
    control=np.flatnonzero(counts[inv]==1);control=control[np.argsort(ids[control],kind='stable')][:128]
    selected=np.r_[largest,other,control];labels=np.r_[np.zeros(len(largest),np.int8),np.ones(len(other),np.int8),np.full(len(control),2,np.int8)]
    return selected,labels,dict(records=len(z),unique_coordinates=len(unique),collision_rows=int(counts[counts>1].sum()),largest_exact_collision=int(counts.max()),
        largest_coordinate=unique[group].tolist() if len(largest) else None,largest_members_selected=len(largest),other_collision_members_selected=len(other),unique_controls_selected=len(control))


def layer_stats(value):
    x=np.asarray(value,dtype=np.float64);assert x.ndim==2 and len(x)>0 and np.isfinite(x).all()
    span=np.ptp(x,axis=0);center=x.mean(0)
    return dict(rows=len(x),features=x.shape[1],constant_features=int(np.count_nonzero(span==0)),all_zero_features=int(np.count_nonzero(np.max(np.abs(x),axis=0)==0)),
        largest_feature_range=float(span.max()),rms_centered_vector=float(np.sqrt(np.mean(np.sum((x-center)**2,axis=1)))),maximum_absolute_value=float(np.max(np.abs(x))))


def qualify():
    ids=np.array([50,10,30,20,40,60]);z=np.array([[0,0],[0,0],[0,0],[1,1],[1,1],[2,2]],np.float32)
    pos,labels,c=census(z,ids);assert np.array_equal(pos[:3],[1,2,0]) and c['collision_rows']==5 and c['largest_exact_collision']==3
    fine=np.array([[1.,0.],[1.+2**-26,0.],[1.+2**-25,0.]],np.float64)
    assert len(np.unique(fine,axis=0))==3 and len(np.unique(fine.astype(np.float32),axis=0))==1
    inputs=np.array([[-3.,-1.],[-2.,-2.],[-1.,-3.]])
    assert layer_stats(inputs)['rms_centered_vector']>0 and layer_stats(np.maximum(inputs,0))['rms_centered_vector']==0
    assert len(np.unique(np.array([[1,2],[1,2],[3,4]]),axis=0))==2
    return dict(stable_selection_and_collision_counts=True,precision_only_collision_fixture=True,distinct_input_dead_relu_fixture=True,duplicate_input_fixture=True)


def register():
    assert not REG.exists();files=[__file__,sources.__file__,main_fits.__file__,projections_v2.__file__,REPO/'basemap/pumap/parametric_umap/core.py',REPO/'basemap/pumap/parametric_umap/models/mlp.py']
    immutable(REG,dict(status='registered',experiment_id='UC-U2-coordinate-collision-diagnostic-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],
        hypothesis='Exact output collisions can reflect repeated canonical inputs, precision-sensitive projection, or a learned region of constant activations. Evaluate unchanged stored weights and identical canonical inputs in CPUFP32/FP64 and trace where variation disappears; do not infer a family-wide capacity limit from collision counts.',
        trigger='The completed MONET largeWshort clean1M profile reports397colliding reference records with a307-record largest group, versus5colliding records in the mediumWshort map. MONET endpoint outcomes are exposed; OpenAlex large outcomes are not yet available. This is an exploratory diagnostic, not confirmation.',
        roster='Both largeA1M/Wshort/2D/seed42 maps against clean1M. For each, census every saved coordinate; choose the largest exact coordinate group (lexicographic coordinate tie break), at most512members by stableID; at most64other collided records and128unique-coordinate controls, by stableID. Also evaluate the matched mediumWshort model on the identical selected inputs. No extra fit, reference population, source embedding, or confirmation.',
        arithmetic='Canonical qualified FP32 input values and stored FP32 weight values remain unchanged. Evaluate separately in CPUFP32 and after exact value-preserving FP64 upcast, with fixed4096-row zero padding and no autocast. Compare both with stored GPUFP32 large-map coordinates. CPU/GPU differences are measured, not hidden behind an acceptance tolerance. Trace each leaf module input/output over the selected largest group.',
        measurements='Full census and selected coverage; unique canonical input rows/families; FP64 cosine spread within the selected largest group; exact output uniqueness and precision differences for every selected subgroup; constant/zero feature counts and centered RMS at each leaf boundary; counts and descriptive B15/250/2000 profiles for existing query roles exactly coinciding with the largest saved coordinate. Preserve zero/small group counts without significance claims.',
        controls=qualify(),identifiability='FP64 persistence with distinct inputs and zero-variation hidden activations supports collapse within this checkpoint and sampled region. Splitting under higher precision supports arithmetic sensitivity. Neither separates training optimization from architecture or proves real-arithmetic equality. A representation-level repeated vector is not proof of a duplicate raw document/image.',
        storage_compatibility='Read retained large reference/query arrays, existing model exports and authorized clean-reference source rows. No initial-width prefix reference arrays are read; their frozen retirement consumers are unchanged.',
        resources=dict(jobs=2,each_seconds=600,threads=4,memory_gib=8,disk_gib=.02,max_cpu_core_hours_with_controllers=1.7,new_gpu_hours=0),
        stopping='One fixed diagnostic per space. No model changes, precision substitution in official scores, selected retraining, thresholds, promotion or automatic retries. Failed identities/source hashes/finite checks stop the affected stage. Ordinary campaign limits apply.'))
    for ds in ['monet','openalex']:
        score=ROOT/'large-scores'/f'{ds}-n1000000-w4096-u323102-clean-r1000000.json'
        enqueue(spec('19zz-collision-diagnostic-'+ds,MODULE+'.collision_diagnostic',['run',ds],threads=4,memory=8,seconds=600,disk=.02,
            outputs=[ROOT/'reports'/f'coordinate-collision-diagnostic-{ds}-v1.json'],card='U2',experiment='UC-U2-coordinate-collision-diagnostic-v1',registration=REG,sources=files),[dict(path=str(score),status='complete')])


def model_values(model,x,nlargest,dtype):
    import torch
    model=model.to(dtype=dtype);trace=[];handles=[]
    if nlargest:
        def capture(name):
            def hook(module,args,output):
                trace.append(dict(layer=name,type=type(module).__name__,input=layer_stats(args[0][:nlargest].detach().cpu().numpy()),output=layer_stats(output[:nlargest].detach().cpu().numpy())))
            return hook
        for name,module in model.named_modules():
            if name and not list(module.children()):handles.append(module.register_forward_hook(capture(name)))
    try:
        with torch.inference_mode():
            batch=torch.zeros((4096,768),dtype=dtype);batch[:len(x)]=torch.as_tensor(x,dtype=dtype);z=model(batch)[:len(x)].cpu().numpy().copy()
    finally:
        for h in handles:h.remove()
    assert np.isfinite(z).all();return z,trace


def parameter_hash(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():h.update(name.encode());h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def run(ds):
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    controls=qualify();sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch
    from threadpoolctl import threadpool_limits
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    sp=ROOT/'large-scores'/f'{ds}-n1000000-w4096-u323102-clean-r1000000.json';score=read(sp);assert score['status']=='complete'
    pr=read(checked(score['projection']));m=pr['models']['w4096-u323102'];cp=checked(m['coordinates']['reference_clean']);coords=np.load(cp,mmap_mode='r')
    source=sources.Source(ds);role=source.role('reference_clean',1000000);assert coords.shape==(len(role),2)
    selected,labels,c=census(coords,role.ids);assert c['collision_rows']==score['density']['collision_rows'] and c['largest_exact_collision']==score['density']['largest_exact_collision']
    with threadpool_limits(limits=4):
        x=role[selected];ids=np.asarray(role.ids[selected],np.int64);assert len(np.unique(ids))==len(ids)
        families=np.asarray(np.load(ROOT/'data'/ds/'components.u32.npy',mmap_mode='r')[role.rows[selected]]);largest=labels==0
        source_groups={}
        for label,name in [(0,'largest_collision'),(1,'other_collisions'),(2,'unique_controls')]:
            mask=labels==label;source_groups[name]=dict(records=int(mask.sum()),unique_input_rows=len(np.unique(x[mask],axis=0)),distinct_families=len(np.unique(families[mask])))
        distances=None
        if largest.sum()>1:
            a=x[largest].astype(np.float64);a/=np.linalg.norm(a,axis=1,keepdims=True);d=np.clip(1-a@a.T,0,2)[np.triu_indices(len(a),1)]
            distances=dict(pairs=len(d),quantile_levels=[0,.1,.5,.9,1],quantiles=np.quantile(d,[0,.1,.5,.9,1]).tolist(),mean=float(d.mean()))
        predictions={};model_reports={}
        for width in [2048,4096]:
            fp=SECONDARY/'fits'/f'{ds}-A1000000-w{width}-d2-s42/fit.json';fit=read(fp);b=fit['inference_models']['323102'];p=checked(dict(path=b['path'],sha256=b['sha256']))
            network=ParametricUMAP.load(str(p),device='cpu').model.eval();before=parameter_hash(network)
            z32,t32=model_values(network,x,int(largest.sum()),torch.float32);z64,t64=model_values(network,x,int(largest.sum()),torch.float64);assert parameter_hash(network)==before
            predictions[f'w{width}_fp32']=z32;predictions[f'w{width}_fp64']=z64;groups={}
            for label,name in [(0,'largest_collision'),(1,'other_collisions'),(2,'unique_controls')]:
                mask=labels==label
                groups[name]=dict(records=int(mask.sum()),unique_cpu_fp32_coordinates=len(np.unique(z32[mask],axis=0)),unique_cpu_fp64_coordinates=len(np.unique(z64[mask],axis=0)),
                    max_abs_cpu_fp32_minus_fp64=float(np.max(np.abs(z32[mask]-z64[mask]))) if mask.any() else None)
            model_reports[str(width)]=dict(fit=bind(fp),model=b,weight_value_hash_fp32=before,fp64_castback_weight_values_exact=True,groups=groups,layer_trace_cpu_fp32=t32,layer_trace_cpu_fp64=t64)
            del network;gc.collect()
        saved=np.asarray(coords[selected]);diff=predictions['w4096_fp32'].astype(np.float64)-saved.astype(np.float64)
        comparison=dict(gpu_fp32_vs_cpu_fp32_max_abs=float(np.max(np.abs(diff))),gpu_fp32_vs_cpu_fp32_exact_rows=int(np.count_nonzero(np.all(diff==0,axis=1))),
            gpu_fp32_vs_cpu_fp64_max_abs=float(np.max(np.abs(predictions['w4096_fp64']-saved))),selected_records=len(ids))
        qcoords=np.load(checked(m['coordinates']['queries']));er=read(checked(score['evaluation']));arr=np.load(checked(score['per_query']));qpos=arr['query_pack_positions'];coincidences={}
        equal=np.all(qcoords==np.asarray(c['largest_coordinate'],np.float32),axis=1) if c['largest_coordinate'] is not None else np.zeros(len(qcoords),bool)
        for label,(a,b) in er['query_ranges'].items():
            mask=(qpos>=a)&(qpos<b)&equal[qpos];n=int(mask.sum())
            coincidences[label]=dict(total_queries=b-a,coincident_queries=n,mean_recall=arr['recall'][mask].mean(0).tolist() if n else None,
                zero_fraction=(arr['recall'][mask]==0).mean(0).tolist() if n else None,scope='Descriptive selected group only; no interval or generalization claim.')
    ap=ROOT/'reports'/f'coordinate-collision-diagnostic-{ds}-v1.npz';np.savez_compressed(ap,reference_positions=selected,ids=ids,families=families,groups=labels,saved_gpu_fp32=saved,**predictions)
    immutable(ROOT/'reports'/f'coordinate-collision-diagnostic-{ds}-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,profile=bind(sp),large_projection=score['projection'],coordinates=bind(cp),roles=bind(source.role_path),
        census=c,source_groups=source_groups,selected_normalized_fp32_source_sha256=hashlib.sha256(x.tobytes()).hexdigest(),largest_group_source_pair_cosine=distances,models=model_reports,precision=comparison,query_coincidences=coincidences,
        per_record=bind(ap),controls=controls,official_scores_changed=False,validity='Exact input/model bindings, full coordinate census agreement, finite values and exact FP64 castback weights passed.',
        mechanism='Selected-region precision and activation diagnosis; inspect where variation disappears. No retraining or population-level causal attribution.',utility='Official tie-aware profiles remain unchanged; a diagnostic arithmetic change is not a serving fix.',promotion='Not assessed.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
