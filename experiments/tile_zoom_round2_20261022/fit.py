"""One fixed-owner coordinate layout with matched graph-pair optimization dose."""
from .common import *
from .sources import catalog
from .project import coordinates,parent_path
from .tiles import grid_from_training
from .geometry import Geometry,adaptive_tree
from .insertion import decode_bounds
import numpy as np
import sys
import time


def key(dataset,n,variant,seed=42,dimension=2):
    return f'{dataset}-{n}-N{dimension}-r2_{variant}-s{seed}'


class Sampler:
    def __init__(self,owners,edges,positive,negative,normalize,seed):
        import torch
        self.n=len(owners);self.positive=positive;self.negative=negative;self.normalize=normalize
        self.rng=torch.Generator(device='cuda').manual_seed(seed+101)
        cells,inverse=np.unique(owners,axis=0,return_inverse=True);counts=np.bincount(inverse)
        order=np.argsort(inverse,kind='stable');position=np.empty(self.n,np.int64);position[order]=np.arange(self.n)
        begins=np.r_[0,np.cumsum(counts)[:-1]]
        src,dst,w=[np.asarray(edges[k]) for k in ('sources','targets','weights')]
        same=inverse[src]==inverse[dst];mask=same if positive=='local' else np.ones(len(src),bool)
        valid=np.flatnonzero(counts[inverse]>1);assert mask.any() and len(valid)>0
        self.c={k:torch.as_tensor(v,device='cuda') for k,v in dict(src=src[mask].astype(np.int64),dst=dst[mask].astype(np.int64),
            counts=counts[inverse],begins=begins[inverse],position=position,order=order,valid=valid).items()}
        self.report=dict(cells=len(cells),source_edges=len(src),retained_edges=int(mask.sum()),
            retained_source_affinity_fraction=float(w[mask].sum(dtype=np.float64)/w.sum(dtype=np.float64)),
            cross_owner_edge_fraction=float((~same).mean()),training_rows_without_local_negative=self.n-len(valid),
            occupancy_quantiles=np.quantile(counts,[0,.25,.5,.75,1]).tolist(),positive_support=positive,
            negative_support=negative,normalize_positive_negative_totals=normalize)

    def sample(self):
        import torch
        c=self.c;rng=self.rng;pos=1638;neg=14746
        chosen=torch.randint(len(c['src']),(pos,),generator=rng,device='cuda')
        ng=0 if self.negative=='local' else int(round(neg*.25));nl=neg-ng
        anchor=c['valid'][torch.randint(len(c['valid']),(nl,),generator=rng,device='cuda')]
        count=c['counts'][anchor];begin=c['begins'][anchor];own=c['position'][anchor]-begin
        pick=(torch.rand(nl,generator=rng,device='cuda')*(count-1)).long();pick=pick+(pick>=own).long()
        local=c['order'][begin+pick];ga=torch.randint(self.n,(ng,),generator=rng,device='cuda')
        gp=torch.randint(self.n-1,(ng,),generator=rng,device='cuda');gp=gp+(gp>=ga).long()
        src=torch.cat((c['src'][chosen],anchor,ga));dst=torch.cat((c['dst'][chosen],local,gp))
        labels=torch.cat((torch.ones(pos,device='cuda'),torch.zeros(neg,device='cuda')))
        nw=torch.cat((((count.float()-1)/(self.n-1)).pow(.75),torch.ones(ng,device='cuda')))
        if self.normalize:nw=nw*(neg/nw.sum())
        weights=torch.cat((torch.ones(pos,device='cuda'),nw))
        return src,dst,labels,weights


def run(dataset,n,variant,seed=42,dimension=2):
    from experiments.tile_zoom_20261022.teacher import setup
    from experiments.tile_zoom_20261022.train import kernel_loss
    torch=setup();n=int(n);seed=int(seed);dimension=int(dimension);start=time.monotonic()
    reg=ROOT/'registrations/experiment-v1.json';assert read(reg)['status']=='registered'
    assert read(ROOT/'reports/coordinate-fit-qualification-v1.json')['status']=='passed'
    assert n in (262144,2000000) and seed in (42,43)
    if variant.startswith('boundary_'):
        assert n==262144
        _,positive,negative=variant.split('_');level=3;normalize=True;steps=4096
    else:
        assert variant in ('uniform3','uniform4','uniform5','adaptive')
        positive=negative='local';normalize=False;level=6 if variant=='adaptive' else int(variant[-1])
        steps=4096 if n==262144 else 16384
    if n==2000000 and (variant!='uniform3' or seed!=42):
        assert (ROOT/'registrations/conditional-followups-v1.json').exists()
    pp=parent_path(dataset,n,dimension);parent=read(pp);base=np.asarray(coordinates(parent,'train_2m'))
    grid=grid_from_training(base)
    grid['levels']=[0,3,4,5,6] if variant=='adaptive' else [0,level]
    out=ROOT/'fits'/key(dataset,n,variant,seed,dimension)
    assert not out.exists();out.mkdir(parents=True)
    tree=adaptive_tree(base,grid) if variant=='adaptive' else None
    geo=Geometry(grid,level,tree);owners,lo,up=geo.route(base)
    gp=out/'geometry.json';write(gp,dict(status='frozen',grid=grid,level=level,tree=tree,
        training_parent=bind(pp),training_rows=n,source_roles=['train_2m'],created_utc=now()))
    if n==2000000:
        ep=Path(read(catalog()[dataset]['parent_spec']['path'])['edges_path'])
        assert bind(ep)==read(ROOT/'reports/source-preflight-v1.json')['datasets'][dataset]['edges']
    else:ep=ROOT/'data'/dataset/str(n)/'fuzzy/fuzzy_edges.npz'
    with np.load(ep) as edges:
        assert int(edges['n_nodes'])==n;sampler=Sampler(owners,edges,positive,negative,normalize,seed)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    b=torch.from_numpy(np.array(base,copy=True)).cuda();lo=torch.from_numpy(lo).cuda();up=torch.from_numpy(up).cuda()
    delta=torch.nn.Parameter(torch.zeros_like(b));opt=torch.optim.Adam([delta],lr=.01)
    seen=torch.zeros(n,device='cuda',dtype=torch.bool);losses=[];t=time.monotonic()
    for step in range(steps):
        src,dst,labels,weights=sampler.sample();endpoints=torch.cat((src,dst))
        seen[src[:1638]]=True;seen[dst[:1638]]=True;opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group['lr']=.01*.5*(1+np.cos(np.pi*step/steps))
        y=decode_bounds(b[endpoints],delta[endpoints],lo[endpoints],up[endpoints])
        loss=kernel_loss(y[:len(src)],y[len(src):],labels,weights);loss.backward()
        assert torch.isfinite(delta.grad).all();opt.step()
        if step%512==0:
            losses.append([step,float(loss.detach())]);print('coordinate fit',dataset,n,variant,step,steps,losses[-1][1],flush=True)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-t
    mp=out/'training-deltas.npy';np.save(mp,delta.detach().cpu().numpy(),allow_pickle=False)
    with torch.inference_mode():
        value=decode_bounds(b,delta,lo,up).cpu().numpy()
        saved=torch.from_numpy(np.load(mp)).cuda()
        np.testing.assert_array_equal(value,decode_bounds(b,saved,lo,up).cpu().numpy())
    p=out/f'train_2m.z{level}.npy';np.save(p,value,allow_pickle=False)
    np.testing.assert_array_equal(np.load(p,mmap_mode='r'),value)
    audit=geo.audit(base,value);assert audit['ownership_violations']==0 and audit['finite']
    write(out/'training.json',dict(status='complete',dataset=dataset,n=n,dimension=dimension,variant=variant,seed=seed,
        level=level,geometry=bind(gp),coordinates=bind(p),model=bind(mp),parent=bind(pp),edges=bind(ep),
        registration=bind(reg),sampler=sampler.report,source=bind(Path(__file__)),fit_seconds=fit_seconds,
        actual_updates=steps,positive_pairs=steps*1638,negative_pairs=steps*14746,positive_training_rows_touched=int(seen.sum()),
        trainable_parameters=n*dimension,loss_trace=losses,containment=audit,saved_model_reload_bitwise=True,
        elapsed_seconds=time.monotonic()-start,completed_utc=now(),sealed_test_opened=False))
    print('coordinate training complete',dataset,n,variant,fit_seconds,flush=True)

if __name__=='__main__':run(*sys.argv[1:])
