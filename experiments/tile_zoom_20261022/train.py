"""Bounded source-conditioned residuals with explicit tile/ghost pair support."""
from __future__ import annotations
import os
os.environ.setdefault('NVIDIA_TF32_OVERRIDE','0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys
import math
import time
import numpy as np
from .common import *
from .sources import Source,catalog
from .project import parent_path,coordinates,array

def register():
    immutable(ROOT/'registrations/residual-mechanism-v1.json',dict(
        schema='tile-zoom-residual-mechanism-v1',architecture=dict(hidden=256,layers=2,activation='SiLU',
            input='normalized original source embedding plus immutable local overview coordinates and two-channel level code',
            output='zero initialized linear residual',levels=[2,3],level_tasks='alternate 2,3; static_fine uses only 3',
            parent='frozen common recipe, trained on actual support',precision='FP32 network and optimizer; FP64 bounded decoder'),
        optimizer=dict(name='AdamW',learning_rate=.001,weight_decay=.01,betas=[.9,.999],eps=1e-8,
            schedule='cosine to zero over exact registered updates',gradient_norm_max=5),
        objective=dict(kernel='UMAP',a=1.9328,b=.7905,positive_target='binary, same common parent objective',
            positives_per_update=1638,negatives_per_update=14746,positive_sampler='uniform directed symmetric fuzzy edges',
            ghost_positives='complete source graph, including nonadjacent owners',tile_positives='same-owner source edges only',
            ghost_negative_fraction_global=.25,tile_negative_fraction_global=0,
            local_negative_weight='((owner_population-1)/(training_rows-1))**0.75',global_negative_weight=1,
            local_negative_selection='uniform distinct owner member; self excluded',
            global_negative_selection='uniform distinct training member; self excluded',
            pair_loss='weighted binary cross entropy in common world coordinates, divided by total pair weight',
            duplicate_accounting='symmetric directed edge mean; both orientations have equal treatment and no ghost replicas are added'),
        arms=['unconstrained','tile_only','ghost','static_fine','unconditioned'],
        steps={'65536':4096,'262144':8192,'2000000':32768},seeds=[42,43],
        grid='training-only centered power-of-two root extent; 4x4 and 8x8 dyadic cells, unbounded overflow',
        canary_updates=256,quality_claim_from_canary=False,test_roles_opened=False,
        large_final_pair='freeze separately after small mechanism readout; mandatory fallback ghost versus tile_only'))

def kernel_loss(src,dst,targets,weights):
    import torch
    r2=(src.float()-dst.float()).square().sum(-1)
    radial=torch.where(r2==0,torch.zeros_like(r2),r2.clamp_min(torch.finfo(r2.dtype).tiny).pow(.7905))
    q=(1+1.9328*radial).reciprocal().clamp(1e-7,1-1e-7)
    loss=torch.nn.functional.binary_cross_entropy(q,targets,reduction='none')
    return (loss*weights).sum()/weights.sum()

class ContextSampler:
    def __init__(self,base,grid,edges,arm,seed,device):
        import torch
        from .tiles import numpy_owner
        self.n=len(base);self.arm=arm;self.device=device
        self.rng=torch.Generator(device=device).manual_seed(seed+101)
        self.context={};self.report={}
        sources,targets,affinity=[np.asarray(edges[k]) for k in ('sources','targets','weights')]
        assert len(sources)==len(targets)==len(affinity)
        for level in (2,3):
            owner=numpy_owner(base,grid,level);cells,inverse=np.unique(owner,axis=0,return_inverse=True)
            counts=np.bincount(inverse);order=np.argsort(inverse,kind='stable');position=np.empty(self.n,np.int64);position[order]=np.arange(self.n)
            begins=np.r_[0,np.cumsum(counts)[:-1]]
            same=inverse[sources]==inverse[targets]
            mask=same if arm=='tile_only' else np.ones(len(sources),bool)
            assert mask.any()
            valid=np.flatnonzero(counts[inverse]>1)
            assert len(valid)>0
            self.context[level]={
                'src':torch.as_tensor(sources[mask].astype(np.int64),device=device),
                'dst':torch.as_tensor(targets[mask].astype(np.int64),device=device),
                'counts':torch.as_tensor(counts[inverse],device=device),
                'begins':torch.as_tensor(begins[inverse],device=device),
                'position':torch.as_tensor(position,device=device),
                'order':torch.as_tensor(order,device=device),
                'valid':torch.as_tensor(valid,device=device)}
            self.report[str(level)]=dict(cells=len(cells),source_edges=len(sources),retained_edges=int(mask.sum()),
                retained_source_affinity_fraction=float(affinity[mask].sum(dtype=np.float64)/affinity.sum(dtype=np.float64)),
                cross_owner_edge_fraction=float((~same).mean()),
                cross_owner_affinity_fraction=float(affinity[~same].sum(dtype=np.float64)/affinity.sum(dtype=np.float64)),
                training_rows_without_local_negative=self.n-len(valid),cell_occupancy_quantiles=np.quantile(counts,[0,.25,.5,.75,1]).tolist())

    def sample(self,level):
        import torch
        c=self.context[level];rng=self.rng;dev=self.device;pos=1638;neg=14746
        chosen=torch.randint(len(c['src']),(pos,),generator=rng,device=dev)
        global_n=0 if self.arm=='tile_only' else int(round(neg*.25))
        local_n=neg-global_n
        anchor=c['valid'][torch.randint(len(c['valid']),(local_n,),generator=rng,device=dev)]
        count=c['counts'][anchor];begin=c['begins'][anchor]
        own=c['position'][anchor]-begin
        pick=(torch.rand(local_n,generator=rng,device=dev)*(count-1)).long()
        pick=pick+(pick>=own).long()
        local=c['order'][begin+pick]
        ga=torch.randint(self.n,(global_n,),generator=rng,device=dev)
        gp=torch.randint(self.n-1,(global_n,),generator=rng,device=dev);gp=gp+(gp>=ga).long()
        src=torch.cat((c['src'][chosen],anchor,ga));dst=torch.cat((c['dst'][chosen],local,gp))
        targets=torch.cat((torch.ones(pos,device=dev),torch.zeros(neg,device=dev)))
        weights=torch.cat((torch.ones(pos,device=dev),((count.float()-1)/(self.n-1)).pow(.75),torch.ones(global_n,device=dev)))
        return src,dst,targets,weights

def run(dataset,n,arm,seed=42,canary='false',dimension=2):
    from basemap.run_controller import require_active_lease
    require_active_lease();t=time.monotonic()
    import torch
    from .tiles import TileResidual,grid_from_training,audit_coordinates
    from experiments.benchmark_20261019.parametric_fit import model_state_sha,NormalizedRole
    n,seed,dimension=int(n),int(seed),int(dimension);canary=str(canary).lower()=='true'
    feature_reuse=arm.startswith('reuse_')
    interaction_arm=arm.removeprefix('reuse_')
    reg_path=ROOT/'registrations'/('feature-reuse-repair-v1.json' if feature_reuse else 'residual-mechanism-v1.json');reg=read(reg_path)
    assert arm in reg['arms'];assert read(ROOT/'reports/containment-scheduler-qualification-v1.json')['status']=='passed'
    pp=parent_path(dataset,n,dimension);parent=read(pp);assert parent['status']=='complete'
    grid=parent.get('grid') or grid_from_training(coordinates(parent,'train_2m'))
    steps=reg['canary_updates'] if canary else reg['steps'][str(n)]
    key=f'{dataset}-{n}-N{dimension}-{arm}-s{seed}'+('-canary' if canary else '')
    out=ROOT/'fits'/key;assert not out.exists();out.mkdir()
    source=Source(dataset)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.85);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    if n==2000000:
        base=read(catalog()[dataset]['parent_spec']['path']);ep=Path(base['edges_path'])
        gather=read(ROOT/'reports/source-preflight-v1.json')['datasets'][dataset]['gather']
        assert bind(gather['path'])==gather
        xp=Path(read(gather['path'])['output']['path'])
        xview=NormalizedRole({},dict(vectors=str(xp),rows=n))
        probe=np.linspace(0,n-1,256,dtype=np.int64)
        np.testing.assert_array_equal(xview[probe],source.vectors('train_2m',probe,normalize=True))
        assert bind(ep)==read(ROOT/'reports/source-preflight-v1.json')['datasets'][dataset]['edges']
    else:
        dp=ROOT/'data'/dataset/str(n);support=read(dp/'support.json')
        xp=Path(support['vectors']['path']);assert bind(xp)==support['vectors']
        xview=np.load(xp,mmap_mode='r');ep=dp/'fuzzy/fuzzy_edges.npz'
    x=torch.empty((n,768),device='cuda',dtype=torch.float32)
    for start in range(0,n,8192):x[start:start+8192]=torch.from_numpy(np.array(xview[start:start+8192],copy=True)).cuda()
    bcpu=coordinates(parent,'train_2m');assert bcpu.shape==(n,dimension)
    b=torch.from_numpy(np.array(bcpu,copy=True)).cuda()
    with np.load(ep) as edges:
        assert int(edges['n_nodes'])==n
        sampler=ContextSampler(bcpu,grid,edges,interaction_arm,seed,'cuda')
    feature_net=h=feature_mean=feature_scale=None
    input_dim=768
    if feature_reuse:
        from .features import features,load_frozen,training_features
        feature_net=load_frozen(dataset,parent)
        h,feature_mean,feature_scale=training_features(feature_net,x)
        input_dim+=h.shape[1]
    # Loading the frozen parent must not change the paired head's seed.
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model=TileResidual(input_dim,dimension,reg['architecture']['hidden'],conditioned=interaction_arm!='unconditioned').cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    binding=dict(dataset=dataset,train_rows=n,dimension=dimension,arm=arm,seed=seed,updates=steps,
        parent=bind(pp),parent_model_sha256=parent['model_sha256'],registration=bind(reg_path),
        grid=grid,edges=bind(ep),runner_source=bind(Path(__file__)),decoder_source=bind(Path(__file__).with_name('tiles.py')),
        sampler=sampler.report,canary=canary,source_roles_opened_for_fit=['train_2m'],parent_frozen=True)
    write(out/'fit_binding.json',binding)
    fit_start=time.monotonic();losses=[];seen=torch.zeros(n,device='cuda',dtype=torch.bool)
    for step in range(steps):
        level=3 if interaction_arm=='static_fine' else (2+step%2)
        src,dst,target,weight=sampler.sample(level)
        endpoints=torch.cat((src,dst));seen[src[:1638]]=True;seen[dst[:1638]]=True
        opt.zero_grad(set_to_none=True)
        lr=.001*.5*(1+math.cos(math.pi*step/steps))
        for group in opt.param_groups:group['lr']=lr
        inputs=torch.cat((x[endpoints],h[endpoints]),dim=1) if feature_reuse else x[endpoints]
        y=model(inputs,b[endpoints],grid,level,constrained=interaction_arm!='unconstrained')
        loss=kernel_loss(y[:len(src)],y[len(src):],target,weight);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
        opt.step()
        if step%256==0:
            value=float(loss.detach());assert math.isfinite(value);losses.append([step,value])
            print('train',key,step,steps,value,flush=True)
        if (step+1)%4096==0:
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),updates=step+1),out/'latest-checkpoint.pt')
    torch.cuda.synchronize();fit_seconds=time.monotonic()-fit_start
    mp=out/'model.pt';torch.save(dict(state_dict=model.state_dict(),binding=binding,
        feature_mean=feature_mean,feature_scale=feature_scale),mp)
    loaded=TileResidual(input_dim,dimension,reg['architecture']['hidden'],conditioned=interaction_arm!='unconditioned').cuda()
    loaded.load_state_dict(torch.load(mp,weights_only=False)['state_dict']);loaded.eval();model.eval()
    with torch.inference_mode():
        for level in (0,2,3):
            probe=torch.cat((x[:32],h[:32]),dim=1) if feature_reuse else x[:32]
            assert torch.equal(model(probe,b[:32],grid,level,interaction_arm!='unconstrained'),loaded(probe,b[:32],grid,level,interaction_arm!='unconstrained'))
            assert torch.equal(loaded(probe,b[:32],grid,0),b[:32])
    seen_count=int(seen.sum());del x,b,h,sampler,opt;torch.cuda.empty_cache()
    inference={};containment={};levels=(3,) if interaction_arm=='static_fine' else (2,3)
    role_counts=[('train_2m',n),('dev_queries',4096),('ref_heldout',1000000 if n==2000000 else 262144)]
    if n==2000000:role_counts.append(('proj_8m',8000000))
    if canary:role_counts=[('dev_queries',4096)]
    with torch.inference_mode():
        for role,count in role_counts:
            basecoords=coordinates(parent,role);assert len(basecoords)>=count
            paths={level:out/f'{role}.z{level}.npy' for level in levels}
            arrays={level:np.lib.format.open_memmap(p,mode='w+',dtype='<f4',shape=(count,dimension)) for level,p in paths.items()}
            rows=source.arrays(role)[0][:count];order=np.argsort(rows,kind='stable')
            for start in range(0,count,8192):
                selected=order[start:start+8192];xx=source.vectors(role,selected,normalize=True)
                xb=torch.from_numpy(xx).cuda();bb=torch.from_numpy(np.array(basecoords[selected],copy=True)).cuda()
                if feature_reuse:xb=torch.cat((xb,(features(feature_net,xb)-feature_mean)/feature_scale),dim=1)
                for level in levels:arrays[level][selected]=loaded(xb,bb,grid,level,interaction_arm!='unconstrained').cpu().numpy()
            records={'0':parent['inference_roles'][role]['coordinates']};audit={}
            for level,a in arrays.items():
                a.flush();check=audit_coordinates(basecoords[:count],a,grid,level)
                assert check['finite']
                if interaction_arm!='unconstrained':assert check['ownership_violations']==0
                records[str(level)]=bind(paths[level]);audit[str(level)]=check
            inference[role]=dict(rows=count,levels=records,stable_ids_prefix_of=bind(source.arrays(role)[3]))
            containment[role]=audit
    result=dict(status='complete',binding=binding,model_path=str(mp),model_sha256=sha(mp),grid=grid,
        inference_roles=inference,containment=containment,fit_seconds=fit_seconds,actual_updates=steps,
        positive_pairs=steps*1638,negative_pairs=steps*14746,positive_training_rows_touched=seen_count,
        root_exact_branch=True,saved_model_reload_bitwise=True,loss_trace=losses,
        residual_parameter_count=sum(p.numel() for p in model.parameters()),torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        elapsed_seconds=time.monotonic()-t,completed_utc=now(),sealed_test_opened=False)
    write(out/'fit_receipt.json',result);source.close();print('residual complete',key,fit_seconds,flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['register']:register()
    else:run(*sys.argv[1:])
