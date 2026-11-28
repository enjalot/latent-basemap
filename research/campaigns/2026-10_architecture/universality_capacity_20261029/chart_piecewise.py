"""H39: internal 64-piece placement functions with unchanged 16 visible charts."""
from .common import *
from . import chart_resolution_depth as prior
from .reference_identity_cache import clone
from experiments.universality_capacity_20261028 import profiles
from experiments.benchmark_20261019 import truth
import numpy as np
import io
import math
import sys
import time
import types

parent = prior.parent
REG = ROOT/'registrations/hierarchy-chart-piecewise-v1.json'
QUAL = ROOT/'reports/hierarchy-chart-piecewise-qualification-v1.json'
ENROLLED = ROOT/'audits/hierarchy-chart-piecewise-enrollment-v1.json'
EXPERIMENT = 'UC-B2-H39-chart-piecewise-v1'
CELLS = {'piecewise':dict(width=36,heads=64,updates=16384,seconds=2100,disk=.043)}


def directory(ds):return ROOT/'hierarchy'/ds/'chart-piecewise-v1'
def cell_dir(ds,cell='piecewise'):assert cell in CELLS;return directory(ds)/cell
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    assert r['cells']==CELLS
    return r


def source_state(ds,count=1000000):
    return clone(prior.source_state,registry=registry,directory=directory)(ds,count)


def route_inside_parent(root,tree,owners):
    node=16+np.asarray(owners,np.int64)
    assert root.shape==(len(node),2) and np.all((node>=16)&(node<32))
    for _ in range(2):
        node=node*2+(root[np.arange(len(root)),tree['axes'][node]]>=tree['cuts'][node])
    assert np.array_equal((node-64)//4,owners)
    return (node-64).astype(np.uint8)


def network():
    torch=parent.configure();width=36
    class Piecewise(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name,a,b in [('w1',768,width),('w2',width,width),('w3',width,3)]:
                self.register_parameter(name,torch.nn.Parameter(torch.empty(64,a,b,device='cuda')))
                self.register_parameter(name.replace('w','b'),torch.nn.Parameter(torch.empty(64,b,device='cuda')))
            generator=torch.Generator(device='cuda').manual_seed(42)
            for name,fan in [('w1',768),('b1',768),('w2',width),('b2',width),('w3',width),('b3',width)]:
                with torch.no_grad():getattr(self,name).uniform_(-1/math.sqrt(fan),1/math.sqrt(fan),generator=generator)
        def forward(self,x):
            x=torch.nn.functional.gelu(torch.bmm(x,self.w1)+self.b1[:,None,:],approximate='none')
            x=torch.nn.functional.gelu(torch.bmm(x,self.w2)+self.b2[:,None,:],approximate='none')
            return torch.bmm(x,self.w3)+self.b3[:,None,:]
    return Piecewise()


def pack(batch,heads):
    """Preserve all 16x256 sampled rows; padding has no contribution to loss."""
    import torch
    assert batch.shape==(16,256,768) and heads.shape==(16,256)
    child=heads%4
    rank=(torch.nn.functional.one_hot(child,4).cumsum(1)-1).gather(2,child[:,:,None])[:,:,0]
    packed=torch.zeros((64,256,768),dtype=batch.dtype,device=batch.device)
    packed[heads.reshape(-1),rank.reshape(-1)]=batch.reshape(-1,768)
    return packed,rank


def predict(model,x,heads,mean,scale):
    torch=parent.configure();heads=np.asarray(heads)
    assert x.ndim==2 and x.shape[1]==768 and len(x)==len(heads) and np.all((heads>=0)&(heads<64))
    result=np.empty((len(x),3),np.float32);groups=[np.flatnonzero(heads==i) for i in range(64)]
    with torch.inference_mode():
        for begin in range(0,max(map(len,groups)),256):
            buffer=np.zeros((64,256,768),np.float32)
            for i,ix in enumerate(groups):
                part=ix[begin:begin+256];buffer[i,:len(part)]=x[part]
            z=model(torch.as_tensor(buffer,device='cuda')).cpu().numpy()
            for i,ix in enumerate(groups):
                part=ix[begin:begin+256]
                result[part]=(z[i,:len(part)].astype(np.float64)*scale[i//4]+mean[i//4]).astype(np.float32)
    assert np.isfinite(result).all();return result


def load_model(path):
    torch=parent.configure();v=read(path)
    if v.get('heads')!=64:return prior.load_model(path)
    model=network();model.load_state_dict(torch.load(checked(v['weights']),map_location='cpu',weights_only=True))
    n=np.load(checked(v['normalization']));return model,n['mean'],n['scale']


def qualify():
    start=time.monotonic();registry();torch=parent.configure();rng=np.random.default_rng(301039)
    roots=rng.normal(size=(4096,2));tree=parent.spatial.make_tree(roots,6)
    roots=np.r_[roots[:128],np.c_[tree['cuts'][16:32],tree['cuts'][16:32]],[[1e6,-1e6]]]
    owners=parent.spatial.route(roots,tree,4)-16
    assert np.array_equal(route_inside_parent(roots,tree,owners),parent.spatial.route(roots,tree,6)-64)
    data=torch.as_tensor(rng.normal(size=(16,277,768)).astype(np.float32),device='cuda')
    labels=torch.as_tensor(rng.normal(size=(16,277,3)).astype(np.float32),device='cuda')
    head_data=torch.arange(16,device='cuda')[:,None]*4+torch.arange(277,device='cuda')[None,:]%4
    for fixed in (False,True):
        heads=head_data[:,:256] if not fixed else torch.arange(16,device='cuda')[:,None].expand(16,256)*4
        batch=data[:,:256];packed,rank=pack(batch,heads)
        assert torch.equal(packed[heads,rank],batch)
        assert (heads*256+rank).unique().numel()==4096
        model=network();raw=model(packed);raw.retain_grad();pred=raw[heads,rank]
        loss=(pred-labels[:,:256]).square().mean((1,2)).sum();loss.backward()
        mask=torch.zeros((64,256),device='cuda',dtype=torch.bool);mask[heads,rank]=True
        assert torch.count_nonzero(raw.grad[~mask])==0
    def new():
        m=network();o=torch.optim.Adam(m.parameters(),lr=.001);g=torch.Generator(device='cuda').manual_seed(301021)
        return m,o,g
    def steps(m,o,g,begin,end):
        control=torch.Generator(device='cuda');control.set_state(g.get_state())
        for step in range(begin,end):
            ix=[torch.randint(277,(256,),generator=g,device='cuda') for _ in range(16)]
            expected=[torch.randint(277,(256,),generator=control,device='cuda') for _ in range(16)]
            assert all(torch.equal(a,b) for a,b in zip(ix,expected))
            batch=torch.stack([v[i] for v,i in zip(data,ix)]);target=torch.stack([v[i] for v,i in zip(labels,ix)])
            heads=torch.stack([v[i] for v,i in zip(head_data,ix)]);packed,rank=pack(batch,heads)
            lr=.00001+.5*(.001-.00001)*(1+math.cos(math.pi*step/8))
            for group in o.param_groups:group['lr']=lr
            o.zero_grad(set_to_none=True);loss=(m(packed)[heads,rank]-target).square().mean((1,2)).sum()
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);o.step()
        assert torch.equal(g.get_state(),control.get_state())
    m,o,g=new();steps(m,o,g,0,4);stream=io.BytesIO()
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=g.get_state()),stream);steps(m,o,g,4,8)
    other,oo,gg=new();stream.seek(0);saved=torch.load(stream,map_location='cpu',weights_only=False)
    other.load_state_dict(saved['model']);oo.load_state_dict(saved['optimizer']);gg.set_state(saved['rng'].cpu());steps(other,oo,gg,4,8)
    assert all(torch.equal(v,other.state_dict()[k]) for k,v in m.state_dict().items())
    for k,v in o.state_dict()['state'].items():
        assert all(torch.equal(x,oo.state_dict()['state'][k][n]) for n,x in v.items())
    assert torch.equal(g.get_state(),gg.get_state())
    x=data.cpu().numpy().reshape(-1,768);heads=head_data.cpu().numpy().reshape(-1);mean=rng.normal(size=(16,3));scale=np.exp(rng.normal(size=(16,3)))
    z=predict(m,x,heads,mean,scale)
    for ix in (np.arange(len(x)-1,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
        assert np.array_equal(z[ix],predict(other,x[ix],heads[ix],mean,scale))
    assert sum(p.numel() for p in m.parameters())==1864128
    immutable(QUAL,dict(status='passed',registration=bind(REG),parameters=1864128,
        packing_rows_and_unique_slots_exact=True,unused_output_gradients_zero=True,sampling_draws_rng_exact=True,
        model_optimizer_rng_resume_exact=True,canonical_reverse_singleton_duplicate_reload_exact=True,
        full_routing_equals_forced_correct_parent=True,canonical_shape=[64,256,768],
        scope='Numerical fixtures only, including all256rows inonechild. Parent MSE weighting and sampling preserved; no scientific replication.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def fit(ds):
    start=time.monotonic();r=registry();out=cell_dir(ds);out.mkdir(parents=True,exist_ok=True)
    if not QUAL.exists() or read(QUAL).get('status')!='passed':
        immutable(out/'fit-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='Numerical qualification unavailable',completed_utc=now()));return
    torch=parent.configure();_,_,_,pre,state,source,support,x=source_state(ds)
    target_binding=r['targets'][ds];target=np.load(checked(read(checked(target_binding))['targets']))
    owner=target['owner'];y=target['d3'];xx=x[parent.SMALL:]
    assert np.array_equal(target['training_ids'],support.ids[parent.SMALL:]) and len(xx)==737856
    fine=np.load(checked(r['fine_states'][ds]));heads=(parent.spatial.route(target['root_coordinates'],fine,6)-64).astype(np.uint8)
    assert np.array_equal(heads//4,owner)
    assert np.array_equal(route_inside_parent(target['root_coordinates'],fine,owner),heads)
    groups=[np.flatnonzero(owner==i) for i in range(16)]
    assert all(len(g)>=256 for g in groups) and np.bincount(heads,minlength=64).min()>256
    basefit=read(checked(r['baseline_fits'][ds]));oldnorm=np.load(checked(basefit['normalization']));mean,scale=oldnorm['mean'],oldnorm['scale']
    norm=out/'normalization-d3.npz';np.savez_compressed(norm,mean=mean,scale=scale)
    data=[torch.as_tensor(xx[g],device='cuda') for g in groups]
    labels=[torch.as_tensor(((y[g].astype(np.float64)-mean[i])/scale[i]).astype(np.float32),device='cuda') for i,g in enumerate(groups)]
    head_groups=[torch.as_tensor(heads[g].astype(np.int64),device='cuda') for g in groups]
    model=network();assert sum(p.numel() for p in model.parameters())==1864128
    initial={k:parent.atlas.sha_bytes(v.detach().cpu().numpy()) for k,v in model.state_dict().items()}
    opt=torch.optim.Adam(model.parameters(),lr=.001);generator=torch.Generator(device='cuda').manual_seed(301021)
    horizon=16384;curve=[];checkpoint=out/'checkpoint-d3.pt';fit_start=time.monotonic()
    def save(step):
        tmp=checkpoint.with_suffix('.tmp');torch.save(dict(step=step,horizon=horizon,heads=64,width=36,
            model=model.state_dict(),optimizer=opt.state_dict(),rng=generator.get_state(),registration=bind(REG),
            targets=target_binding,normalization=bind(norm),router=r['fine_states'][ds]),tmp);os.replace(tmp,checkpoint)
    for step in range(horizon):
        ix=[torch.randint(len(g),(256,),generator=generator,device='cuda') for g in groups]
        batch=torch.stack([v[j] for v,j in zip(data,ix)]);target_batch=torch.stack([v[j] for v,j in zip(labels,ix)])
        h=torch.stack([v[j] for v,j in zip(head_groups,ix)]);packed,slots=pack(batch,h)
        lr=.00001+.5*(.001-.00001)*(1+math.cos(math.pi*step/horizon))
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True);pred=model(packed)[h,slots];per_owner=(pred-target_batch).square().mean((1,2));loss=per_owner.sum()
        assert bool(torch.isfinite(loss));loss.backward();gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        assert bool(torch.isfinite(gradient));opt.step()
        if step==63:
            torch.cuda.synchronize();pilot=time.monotonic()-fit_start;save(64)
            forecast=4*pilot*(horizon-64)/64+90;remaining=2100-(time.monotonic()-start)
            immutable(out/'fit-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',
                first64_update_seconds=pilot,forecast_remaining_seconds=forecast,available_seconds=remaining,
                formula='4*actualfirst64update time*remainingupdates/64+90;pilot counts',registration=bind(REG),created_utc=now()))
            assert forecast<remaining
        if (step+1)%256==0:
            torch.cuda.synchronize();curve.append(dict(update=step+1,normalized_mse_per_owner=per_owner.detach().cpu().tolist(),learning_rate=lr,gradient_norm=float(gradient)))
            write(out/'fit-live.json',dict(status='running',updates=step+1,horizon=horizon,last=curve[-1],updated_utc=now()))
        if (step+1)%1024==0:save(step+1)
    z=predict(model,xx,heads,mean,scale);err=np.square((z.astype(np.float64)-y)/scale[owner])
    train=np.stack([err[g].mean(0) for g in groups]);weights=out/'model-d3.pt'
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},weights)
    other=network();other.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    assert np.array_equal(z[:256],predict(other,xx[:256],heads[:256],mean,scale))
    baseline,bm,bs=prior.load_model(checked(r['baseline_fits'][ds]));assert np.array_equal(mean,bm) and np.array_equal(scale,bs)
    bz=parent.predict(baseline,xx,owner,mean,scale);be=np.square((bz.astype(np.float64)-y)/scale[owner])
    bt=np.stack([be[g].mean(0) for g in groups]);assert np.array_equal(bt,np.asarray(basefit['training_normalized_mse_per_owner_axis']))
    subgroups=[np.flatnonzero(heads==i) for i in range(64)]
    immutable(out/'fit-d3.json',dict(status='complete',registration=bind(REG),dataset=ds,cell='piecewise',dimension=3,
        heads=64,width=36,parameters=sum(p.numel() for p in model.parameters()),successful_updates=horizon,
        weights=bind(weights),normalization=bind(norm),targets=target_binding,initial_parameter_hashes=initial,
        learning_curve=curve,training_normalized_mse_per_owner_axis=train.tolist(),training_rows_per_owner=[len(g) for g in groups],
        baseline_training_mse_per_owner_axis=bt.tolist(),baseline_training_summary_exact=True,final_reload_exact=True,
        training_rows_per_subhead=[len(g) for g in subgroups],training_mse_per_subhead_axis=[err[g].mean(0).tolist() for g in subgroups],
        baseline_training_mse_per_subhead_axis=[be[g].mean(0).tolist() for g in subgroups],training_subheads_sha256=parent.atlas.sha_bytes(heads),
        sampling_group_row_hashes=[truth.array_sha256(np.asarray(target['training_ids'][g],np.int64)) for g in groups],
        mean_exposures_per_training_row=[horizon*256/len(g) for g in groups],
        architecture='64 independent768→36→36→3 exactGELU subheads within16unchanged parent-coordinate charts; no learned scale sharing.',
        scope='SameH25labels/normalization/sampling/updatesequence/objective/schedule. Internal64routing changesfunctionallocation at+1.02054%parameters, not visibility/teacher/coverage. Padded computation differs.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/'fit-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),
        fit=bind(out/'fit-d3.json'),optimizer_checkpoint=bind(checkpoint),resume_qualification=bind(QUAL),
        checkpoint_scope='Finalmodel/Adam/RNGretained; future continuation needs new bounded admission.',completed_utc=now()));source.close()


def project(ds):
    start=time.monotonic();r=registry();out=cell_dir(ds);out.mkdir(parents=True,exist_ok=True)
    if not (out/'fit-d3.json').exists():
        immutable(directory(ds)/'projection-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No valid fit',completed_utc=now()));return
    model,mean,scale=load_model(out/'fit-d3.json')
    _,_,inp,pre,state,source,support,x=source_state(ds,parent.SMALL)
    role=np.load(checked(pre['roles']));q,pos,_=parent.atlas.query_pack(ds,parent.atlas.registry());qx=q['vectors'][pos];qi=q['ids'][pos]
    root=np.load(checked(read(checked(inp['root_projection']))['arrays']));fine=np.load(checked(r['fine_states'][ds]))
    qo=fine['query_owner'];ro=fine['reference_owner'][:1000000]
    assert np.array_equal(qo//4,root['query_owner']) and np.array_equal(ro//4,root['reference_owner'][:1000000])
    assert np.array_equal(parent.spatial.route(root['queries_global'],fine,6)-64,qo)
    assert np.array_equal(parent.spatial.route(root['reference_global'][:1000000],fine,6)-64,ro)
    ref=source.role('reference_clean',1000000)
    assert np.array_equal(ref.ids,role['reference_ids'][:1000000]) and np.array_equal(qi,role['query_ids'])
    def request(v,heads):return predict(model,v,heads,mean,scale)
    bulk=np.tile(np.arange(4096,5120),16);times=[]
    for repeat in range(2):
        tick=time.monotonic();v=request(qx[bulk],qo[bulk]);times.append(time.monotonic()-tick)
        if repeat:assert np.array_equal(v,previous)
        previous=v
    io_old=read(checked(inp['root_projection']))['source_read_seconds']
    forecast=4*times[-1]*(1000000+len(qi))/len(bulk)+2*io_old/4+120;remaining=600-(time.monotonic()-start)
    immutable(directory(ds)/'projection-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),
        cold_warm_seconds=times,inherited4m_source_seconds=io_old,forecast_remaining_seconds=forecast,available_seconds=remaining,
        formula='4*warm16384*(1M+5120)/16384+2*old4MsourceIO/4+120',created_utc=now()));assert forecast<remaining
    qz=request(qx,qo)
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):assert np.array_equal(request(qx[ix],qo[ix]),qz[ix])
    rm=np.empty((1000000,3),np.float32);order=np.argsort(ref.rows,kind='stable');load_s=predict_s=0.;digest=hashlib.sha256()
    for begin in range(0,len(ref),20000):
        ix=order[begin:begin+20000];tick=time.monotonic();v=ref[ix];load_s+=time.monotonic()-tick
        digest.update(ix.tobytes());digest.update(v.tobytes());tick=time.monotonic();rm[ix]=request(v,ro[ix]);predict_s+=time.monotonic()-tick
        if begin%200000==0:write(directory(ds)/'projection-live.json',dict(status='running',rows_completed=begin+len(ix),updated_utc=now()))
    ix=np.array([0,len(ref)-1,0]);assert np.array_equal(request(ref[ix],ro[ix]),rm[ix])
    forced=route_inside_parent(root['queries_global'],fine,root['query_owner']^1)
    sibling=request(qx,forced);internal=request(qx,qo^1)
    arrays=dict(queries_d3=qz,reference_d3=rm,queries_d3_sibling=sibling,queries_d3_internal_sibling=internal,query_subhead=qo)
    path=out/'projection.npz';np.savez_compressed(path,**arrays)
    with np.load(path) as a:
        for k,v in arrays.items():assert np.array_equal(a[k],v)
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,cell='piecewise',arrays=bind(path),
        fits={'d3':bind(out/'fit-d3.json')},available_dimensions=[3],reference_ids_sha256=truth.array_sha256(np.asarray(ref.ids,np.int64)),
        query_ids_sha256=truth.array_sha256(np.asarray(qi,np.int64)),source_stream_sha256=digest.hexdigest(),source_read_seconds=load_s,
        prediction_seconds=predict_s,source_pca_verified_rows=source.verified_rows,canonical_shape=[64,256,768],
        reverse_singleton_duplicate_reload_reference_witness_exact=True,visible_parent_owners_exact=True,
        counterfactual='Internal sibling=leafIDxor1, within sameparent. Neighborparent=parentIDxor1 followedbyitsoriginaltwoKDcuts; mayextrapolate. No rerouting or refitting old points.',completed_utc=now()))
    immutable(directory(ds)/'projection-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),
        projections=[bind(out/'projection.json')],elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def evaluate(action,ds):
    assert action in ('score','movement');registry();out=cell_dir(ds);out.mkdir(parents=True,exist_ok=True)
    if not (out/'projection.json').exists():
        immutable(out/(action+'-attempt.json'),dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No valid projection',completed_utc=now()));return
    adapter=types.SimpleNamespace(registry=registry,directory=cell_dir,REG=REG,REFERENCES=parent.REFERENCES,
        atlas=parent.atlas,base=parent.base,geometry=parent.geometry,ROOT_SUPPORT=parent.ROOT_SUPPORT)
    def record(path,value):
        if Path(path).name=='movement.json' and 'metric_order' in value:
            value=dict(value,scientific_status='complete',declared_dimension_scope='Native3Donly',
                subhead_counterfactual='Forcedneighborparent followedbyits twofrozen childcuts; internalleafsibling disagreement is separately reported.')
        if Path(path).name=='d3-profile.json' and 'groups' in value:
            value=dict(value,mechanism='Replace16larger placementfunctions by64smaller internalfunctions withinunchanged16visibleparent charts. Exactteacher,referencevisibility andsourcecoveragefixed; no learnedscale sharing.')
        immutable(path,value)
    meta=clone(prior.evaluation.metadata,study=adapter)
    f=clone(getattr(prior.evaluation,action),study=adapter,metadata=meta,immutable=record)
    if action=='score':f(ds,3)
    else:f(ds)
    result=out/('d3-profile.json' if action=='score' else 'movement.json')
    immutable(out/(action+'-attempt.json'),dict(status='complete',scientific_status='complete',registration=bind(REG),result=bind(result),completed_utc=now()))


def compare(ds):
    def record(path,value):
        if Path(path).name=='contrasts.json':
            value=dict(value,scope='Oneprimarypiecewise-minus-H25contrast plusseparateteacherpreservation ineachdataset. Original16visiblewindows/coverage/labels/samplingfixed;64internallearnedfunctions,+1.02054%parameters. No learnedsharing,confirmationorfit/draw claim.')
        immutable(path,value)
    clone(prior.compare,registry=registry,directory=directory,cell_dir=cell_dir,CELLS=CELLS,REG=REG,immutable=record)(ds)


def internal_seams(ds):
    r=registry();out=cell_dir(ds)
    if not (out/'projection.json').exists():
        immutable(directory(ds)/'internal-seams.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No valid projection',completed_utc=now()));return
    role=np.load(checked(read(checked(r['inputs'][ds]['support_prepare']))['roles']));selected=role['selected_positions']
    a=np.load(checked(read(out/'projection.json')['arrays']));teacher=np.load(checked(read(checked(r['inputs'][ds]['baseline_profiles']['d3']))['per_query']))
    assert np.array_equal(teacher['query_ids'],role['query_ids'][selected])
    norm=np.load(checked(read(out/'fit-d3.json')['normalization']));owner=a['query_subhead'][selected]//4
    delta=a['queries_d3'][selected].astype(np.float64)-a['queries_d3_internal_sibling'][selected]
    length=np.linalg.norm(delta,axis=1);radius=np.sqrt(teacher['map_top15_distance_squared'][:,-1]);positive=radius>0
    values=np.c_[length,np.square(delta/norm['scale'][owner]).mean(1)]
    names=['internal_sibling_native_displacement','internal_sibling_parent_normalized_MSE']
    families=role['query_families'][selected];ids=role['query_ids'][selected]
    cohorts={'all':np.arange(len(ids))};cohorts.update({f'parent_{i}':np.flatnonzero(owner==i) for i in range(16)})
    path=directory(ds)/'internal-seams.npz';ratio=np.divide(length,radius,out=np.zeros_like(length),where=positive)
    np.savez_compressed(path,query_ids=ids,families=families,values=values,positive_teacher_radius=positive,displacement_per_teacher15_radius=ratio)
    immutable(directory(ds)/'internal-seams.json',dict(status='complete',scientific_status='complete',registration=bind(REG),dataset=ds,
        per_query=bind(path),feature_names=names,groups={k:profiles.mean_intervals(values[ix],families[ix]) for k,ix in cohorts.items() if len(ix)>=30},
        native_displacement_quantiles=np.quantile(length,[0,.1,.5,.9,.95,.99,1]).tolist(),quantile_levels=[0,.1,.5,.9,.95,.99,1],
        positive_teacher_radius_rows=int(positive.sum()),zero_teacher_radius_rows=int((~positive).sum()),
        teacher_radius_units_quantiles=np.quantile(ratio[positive],[0,.1,.5,.9,.95,.99,1]).tolist() if positive.any() else None,
        conceptual_baseline='H25singlefunction insideeachparent doesnotchange underaninternalchildswitch; its same-pointinternaldifference isidenticallyzero.',
        scope='Same-pointextrapolationtoimmediateinternalKD sibling, exactsameparentcoordinateframe. Conditionalfixedfitfamilyintervals,notobservednavigationjumps,continuousseamboundsornewqualitygate.',completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
