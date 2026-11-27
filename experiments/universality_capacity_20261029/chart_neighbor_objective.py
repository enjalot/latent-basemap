"""H41 draft: direct local ordering distillation with unchanged chart functions."""
from .common import *
from . import chart_resolution_depth as prior
from .reference_identity_cache import clone
from experiments.benchmark_20261019 import truth
from scipy.spatial import cKDTree
import numpy as np
import io
import math
import sys
import time
import types

parent=prior.parent
REG=ROOT/'registrations/hierarchy-chart-neighbor-objective-v1.json'
QUAL=ROOT/'reports/hierarchy-chart-neighbor-objective-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-chart-neighbor-objective-enrollment-v1.json'
EXPERIMENT='UC-B2-H41-chart-neighbor-objective-v1'
CELLS={'neighborhood':dict(width=128,depth=2,updates=16384,seconds=1200,disk=.043)}
COEFFICIENT=.01


def directory(ds):return ROOT/'hierarchy'/ds/'chart-neighbor-objective-v1'
def cell_dir(ds,cell='neighborhood'):assert cell in CELLS;return directory(ds)/cell
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    assert r['cells']==CELLS and r['coefficient']==COEFFICIENT
    return r
def source_state(ds,count=1000000):return clone(prior.source_state,registry=registry,directory=directory)(ds,count)
def load_model(path):return prior.load_model(path)


def mixed(ids,salt):
    z=np.asarray(ids,np.uint64)^np.uint64(salt)
    z=(z^(z>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    z=(z^(z>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return z^(z>>np.uint64(31))


def neighbor_bank(z,ids):
    z=np.asarray(z,np.float64);ids=np.asarray(ids,np.int64);n=len(z)
    assert z.shape==(n,3) and n>66 and len(np.unique(ids))==n and np.isfinite(z).all()
    tree=cKDTree(z);_,candidates=tree.query(z,k=66,eps=0,workers=1)
    neighbors=np.empty((n,64),np.int32);radius=np.empty(n,np.float64);expanded=0
    for i,cand in enumerate(candidates):
        cand=cand[cand!=i];dist=np.square(z[cand]-z[i]).sum(1);order=np.lexsort((ids[cand],dist));cand,dist=cand[order],dist[order]
        if dist[63]==dist[64]:
            expanded+=1;rr=np.nextafter(np.sqrt(dist[63]),np.inf)
            cand=np.asarray(tree.query_ball_point(z[i],rr,eps=0,workers=1),np.int64);cand=cand[cand!=i]
            dist=np.square(z[cand]-z[i]).sum(1);order=np.lexsort((ids[cand],dist));cand,dist=cand[order],dist[order]
        assert len(cand)>=64 and np.all(dist[1:]>=dist[:-1])
        neighbors[i]=cand[:64];radius[i]=dist[14]
    a=mixed(ids,301031410);b=mixed(ids,301031411);c=mixed(ids,301031412);d=mixed(ids,301031413)
    p0=(a%15).astype(np.int64);p1=(p0+1+(b%14).astype(np.int64))%15
    n0=(c%49).astype(np.int64);n1=(n0+1+(d%48).astype(np.int64))%49
    rows=np.arange(n)[:,None];pos=neighbors[rows,np.c_[p0,p1]];neg=neighbors[rows,np.c_[15+n0,15+n1]]
    positive=radius[radius>0];median=float(np.median(positive)) if len(positive) else 1.
    temperature=np.maximum(radius,median*1e-6).astype(np.float32)
    dp=np.square(z[pos]-z[:,None,:]).sum(2);dn=np.square(z[neg]-z[:,None,:]).sum(2)
    assert np.all(dn>=dp) and np.all(pos!=np.arange(n)[:,None]) and np.all(neg!=np.arange(n)[:,None])
    probability=(1/(1+np.exp(-(dn-dp)/temperature[:,None]))).astype(np.float32)
    assert np.isfinite(probability).all() and np.all((probability>=.5)&(probability<=1))
    return dict(positive=pos,negative=neg,temperature=temperature,teacher_probability=probability),neighbors,radius,dict(
        rows=n,expanded_cutoff_ties=expanded,zero_radius_rows=int((radius==0).sum()),positive_radius_median_squared=median,
        temperature_floor=median*1e-6,all_zero_radius=not len(positive),teacher_probability_mean=float(probability.mean(dtype=np.float64)),
        neighbor_ids_sha256=hashlib.sha256(ids[neighbors].tobytes()).hexdigest())


def oracle(z,ids,neighbors,radius,positions):
    z=np.asarray(z,np.float64);ids=np.asarray(ids,np.int64)
    for i in positions:
        dist=np.square(z-z[i]).sum(1);dist[i]=np.inf;expected=np.lexsort((ids,dist))[:64]
        assert np.array_equal(neighbors[i],expected)
        assert radius[i]==dist[expected[14]]
    return dict(witnesses=len(positions),all64_neighbor_ids_exact=True,self_excluded=True,radius15_squared_exact=True)


def objective(pred,target,scale,temperature,probability,coefficient=COEFFICIENT):
    import torch
    q,p,n=pred[:,:256],pred[:,256:512],pred[:,512:768]
    mse=(q-target).square().mean((1,2))
    dp=((q-p)*scale[:,None,:]).square().sum(2);dn=((q-n)*scale[:,None,:]).square().sum(2)
    logits=(dn-dp)/temperature
    bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,probability,reduction='none').mean(1)
    per=mse+coefficient*bce
    return per,per.sum(),mse,bce


def draw(data,labels,bank,gen,pgen):
    import torch
    ix=[torch.randint(len(v),(256,),generator=gen,device='cuda') for v in data]
    choices=[torch.randint(2,(256,),generator=pgen,device='cuda') for v in data]
    batch=[];target=[];temp=[];prob=[]
    for x,y,b,j,k in zip(data,labels,bank,ix,choices):
        batch.append(torch.cat((x[j],x[b['positive'][j,k]],x[b['negative'][j,k]]),dim=0))
        target.append(y[j]);temp.append(b['temperature'][j]);prob.append(b['teacher_probability'][j,k])
    return torch.stack(batch),torch.stack(target),torch.stack(temp),torch.stack(prob)


def qualify():
    start=time.monotonic();registry();torch=parent.configure();rng=np.random.default_rng(30103141);records=[]
    for kind in ('random','duplicates','all_tied'):
        z=rng.normal(size=(150,3)).astype(np.float32);ids=(rng.permutation(150)*17+5).astype(np.int64)
        if kind=='duplicates':z[:80]=0
        if kind=='all_tied':z[:]=0
        bank,nn,rad,stat=neighbor_bank(z,ids);check=oracle(z,ids,nn,rad,np.arange(150))
        perm=rng.permutation(150);other,on,orr,os=neighbor_bank(z[perm],ids[perm])
        for key in ('positive','negative'):assert np.array_equal(ids[perm][other[key]],ids[bank[key][perm]])
        for key in ('temperature','teacher_probability'):assert np.array_equal(other[key],bank[key][perm])
        records.append(dict(kind=kind,oracle=check,stableID_permutation_exact=True,stats=stat))
    data=[torch.as_tensor(rng.normal(size=(277,768)).astype(np.float32),device='cuda') for _ in range(16)]
    labels=[torch.as_tensor(rng.normal(size=(277,3)).astype(np.float32),device='cuda') for _ in range(16)]
    bank=[dict(positive=torch.as_tensor(rng.integers(277,size=(277,2)),device='cuda'),negative=torch.as_tensor(rng.integers(277,size=(277,2)),device='cuda'),
        temperature=torch.as_tensor(rng.uniform(.1,2,size=277).astype(np.float32),device='cuda'),teacher_probability=torch.as_tensor(rng.uniform(.5,1,size=(277,2)).astype(np.float32),device='cuda')) for _ in range(16)]
    scale=torch.as_tensor(rng.uniform(.5,2,size=(16,3)).astype(np.float32),device='cuda')
    def new():
        m=parent.network(3,width=128);o=torch.optim.Adam(m.parameters(),lr=.001)
        return m,o,torch.Generator(device='cuda').manual_seed(301021),torch.Generator(device='cuda').manual_seed(301041)
    def steps(m,o,g,pg,begin,end):
        for step in range(begin,end):
            batch,y,t,p=draw(data,labels,bank,g,pg);o.zero_grad(set_to_none=True);per,loss,mm,bb=objective(m(batch),y,scale,t,p)
            assert bool(torch.isfinite(loss));loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);o.step()
    m,o,g,pg=new();reference=torch.Generator(device='cuda').manual_seed(301021)
    steps(m,o,g,pg,0,4)
    for repeat in range(4):
        for x in data:torch.randint(len(x),(256,),generator=reference,device='cuda')
    assert torch.equal(g.get_state(),reference.get_state())
    buf=io.BytesIO();torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=g.get_state(),pair_rng=pg.get_state()),buf)
    steps(m,o,g,pg,4,8);other,oo,gg,pp=new();buf.seek(0);state=torch.load(buf,map_location='cpu',weights_only=False)
    other.load_state_dict(state['model']);oo.load_state_dict(state['optimizer']);gg.set_state(state['rng'].cpu());pp.set_state(state['pair_rng'].cpu());steps(other,oo,gg,pp,4,8)
    assert all(torch.equal(v,other.state_dict()[k]) for k,v in m.state_dict().items())
    for k,v in o.state_dict()['state'].items():assert all(torch.equal(x,oo.state_dict()['state'][k][n]) for n,x in v.items())
    assert torch.equal(g.get_state(),gg.get_state()) and torch.equal(pg.get_state(),pp.get_state())
    batch,y,t,p=draw(data,labels,bank,g,pg);pred=m(batch).detach().requires_grad_(True)
    per,loss,mm,bb=objective(pred,y,scale,t,p,coefficient=0);assert torch.equal(per,(pred[:,:256]-y).square().mean((1,2)))
    loss.backward();assert torch.count_nonzero(pred.grad[:,256:])==0
    flat=np.concatenate([x.cpu().numpy() for x in data]);owner=np.repeat(np.arange(16),277);mean=np.zeros((16,3));norm=np.ones((16,3))
    result=parent.predict(m,flat,owner,mean,norm)
    for ix in (np.arange(len(flat)-1,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):assert np.array_equal(result[ix],parent.predict(other,flat[ix],owner[ix],mean,norm))
    immutable(QUAL,dict(status='passed',registration=bind(REG),fixtures=records,query_sampling_rng_exact=True,model_optimizer_both_rng_resume_exact=True,
        zero_coefficient_original_MSE_and_zero_aux_gradient_exact=True,canonical_reverse_singleton_duplicate_reload_exact=True,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def targets(ds):
    start=time.monotonic();r=registry();out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    if not QUAL.exists() or read(QUAL)['status']!='passed':immutable(out/'target-attempt.json',dict(status='complete',scientific_status='unresolved',reason='Qualification unavailable',registration=bind(REG),completed_utc=now()));return
    target_binding=r['targets'][ds];old=np.load(checked(read(checked(target_binding))['targets']));y=old['d3'];owner=old['owner'];ids=np.asarray(old['training_ids'],np.int64)
    assert len(ids)==737856 and y.shape==(len(ids),3)
    arrays={k:np.empty((len(ids),2),np.int32 if k in ('positive','negative') else np.float32) for k in ('positive','negative','teacher_probability')}
    arrays['temperature']=np.empty(len(ids),np.float32);records=[]
    for i in range(16):
        ix=np.flatnonzero(owner==i);bank,neighbors,radius,stat=neighbor_bank(y[ix],ids[ix]);positions=np.linspace(0,len(ix)-1,32,dtype=np.int64)
        check=oracle(y[ix],ids[ix],neighbors,radius,positions)
        for key in arrays:arrays[key][ix]=bank[key]
        records.append(dict(owner=i,oracle=check,stats=stat,group_ids_sha256=truth.array_sha256(ids[ix])))
    path=out/'pair-targets.npz';np.savez_compressed(path,**arrays)
    with np.load(path) as check:
        for key,v in arrays.items():assert check[key].dtype==v.dtype and np.array_equal(check[key],v)
    result=out/'pair-targets.json';immutable(result,dict(status='complete',registration=bind(REG),dataset=ds,old_targets=target_binding,arrays=bind(path),
        training_ids_sha256=truth.array_sha256(ids),owners_sha256=parent.atlas.sha_bytes(owner),parents=records,
        definition='Native3Dteacher-coordinate64NN withinoriginalparent, selfexcluded andstableIDs. TwoID-deterministicpairs perrow: positive ranks1..15,negative16..64. Teacherprobability sigmoid((negative squared distance-positive squared distance)/temperature). Temperature=max(teacher15radius squared,positiveparentmedian*1e-6). Onlyexisting737856traininglabels.',
        new_source_relationships=False,new_source_graph=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/'target-attempt.json',dict(status='complete',scientific_status='complete',targets=bind(result),registration=bind(REG),completed_utc=now()))


def pair_diagnostic(z,groups,bank,scale):
    records=[]
    for i,g in enumerate(groups):
        a=z[g].astype(np.float64);pp=bank['positive'][g];nn=bank['negative'][g];temp=bank['temperature'][g,None];q=bank['teacher_probability'][g]
        dp=np.square(a[:,None,:]-a[pp]).sum(2);dn=np.square(a[:,None,:]-a[nn]).sum(2);logit=(dn-dp)/temp
        loss=np.logaddexp(0,logit)-q*logit
        records.append(dict(owner=i,pairs=int(q.size),BCE_mean=float(loss.mean()),strict_teacher_order_fraction=float((q>.5).mean()),
            student_positive_closer_fraction=float((logit>0).mean()),student_tied_fraction=float((logit==0).mean())))
    return records


def fit(ds):
    start=time.monotonic();r=registry();out=cell_dir(ds);out.mkdir(parents=True,exist_ok=True);tp=directory(ds)/'pair-targets.json'
    target_job=next(j['id'] for j in r['stages'] if j['action']=='targets' and j['dataset']==ds)
    target_receipt=ROOT/'jobs'/target_job/'receipt.json'
    if not QUAL.exists() or read(QUAL)['status']!='passed' or not tp.exists() or not target_receipt.exists() or read(target_receipt)['status']!='complete':
        immutable(out/'fit-attempt.json',dict(status='complete',scientific_status='unresolved',reason='Qualified pair targets unavailable',registration=bind(REG),completed_utc=now()));return
    torch=parent.configure();_,_,_,pre,state,source,support,x=source_state(ds);target_binding=r['targets'][ds]
    target=np.load(checked(read(checked(target_binding))['targets']));owner,y=target['owner'],target['d3'];xx=x[parent.SMALL:];groups=[np.flatnonzero(owner==i) for i in range(16)]
    assert len(xx)==737856 and np.array_equal(target['training_ids'],support.ids[parent.SMALL:])
    meta=read(tp);bank0=dict(np.load(checked(meta['arrays'])))
    assert meta['old_targets']==target_binding and meta['training_ids_sha256']==truth.array_sha256(np.asarray(target['training_ids'],np.int64)) and meta['owners_sha256']==parent.atlas.sha_bytes(owner)
    baseline=read(checked(r['baseline_fits'][ds]));oldnorm=np.load(checked(baseline['normalization']));mean,scale=oldnorm['mean'],oldnorm['scale']
    norm=out/'normalization-d3.npz';np.savez_compressed(norm,mean=mean,scale=scale)
    data=[torch.as_tensor(xx[g],device='cuda') for g in groups];labels=[torch.as_tensor(((y[g].astype(np.float64)-mean[i])/scale[i]).astype(np.float32),device='cuda') for i,g in enumerate(groups)]
    bank=[{key:torch.as_tensor(v[g].astype(np.int64) if key in ('positive','negative') else v[g],device='cuda') for key,v in bank0.items()} for g in groups]
    scale_t=torch.as_tensor(scale.astype(np.float32),device='cuda');model=parent.network(3,width=128)
    initial={k:parent.atlas.sha_bytes(v.detach().cpu().numpy()) for k,v in model.state_dict().items()};assert initial==baseline['initial_parameter_hashes']
    opt=torch.optim.Adam(model.parameters(),lr=.001);gen=torch.Generator(device='cuda').manual_seed(301021);pgen=torch.Generator(device='cuda').manual_seed(301041)
    horizon=16384;curve=[];checkpoint=out/'checkpoint-d3.pt';fitstart=time.monotonic()
    def save(step):
        tmp=checkpoint.with_suffix('.tmp');torch.save(dict(step=step,horizon=horizon,width=128,depth=2,model=model.state_dict(),optimizer=opt.state_dict(),rng=gen.get_state(),pair_rng=pgen.get_state(),registration=bind(REG),targets=target_binding,pair_targets=bind(tp),normalization=bind(norm)),tmp);os.replace(tmp,checkpoint)
    for step in range(horizon):
        batch,target_batch,temp,prob=draw(data,labels,bank,gen,pgen)
        lr=.00001+.5*(.001-.00001)*(1+math.cos(math.pi*step/horizon))
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True);per,loss,mm,bb=objective(model(batch),target_batch,scale_t,temp,prob)
        assert bool(torch.isfinite(loss));loss.backward();gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),5.);assert bool(torch.isfinite(gradient));opt.step()
        if step==63:
            torch.cuda.synchronize();pilot=time.monotonic()-fitstart;save(64);forecast=4*pilot*(horizon-64)/64+90;remaining=1200-(time.monotonic()-start)
            immutable(out/'fit-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),first64_update_seconds=pilot,forecast_remaining_seconds=forecast,available_seconds=remaining,formula='4*first64update time*remainingupdates/64+90;pilotcounts',created_utc=now()));assert forecast<remaining
        if (step+1)%256==0:
            torch.cuda.synchronize();curve.append(dict(update=step+1,objective_per_owner=per.detach().cpu().tolist(),normalized_mse_per_owner=mm.detach().cpu().tolist(),pair_BCE_per_owner=bb.detach().cpu().tolist(),learning_rate=lr,gradient_norm=float(gradient)))
            write(out/'fit-live.json',dict(status='running',updates=step+1,horizon=horizon,last=curve[-1],updated_utc=now()))
        if (step+1)%1024==0:save(step+1)
    z=parent.predict(model,xx,owner,mean,scale);err=np.square((z.astype(np.float64)-y)/scale[owner]);train=np.stack([err[g].mean(0) for g in groups])
    weights=out/'model-d3.pt';torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},weights);other=parent.network(3,width=128);other.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    assert np.array_equal(z[:256],parent.predict(other,xx[:256],owner[:256],mean,scale))
    bm,bmean,bscale=load_model(checked(r['baseline_fits'][ds]));assert np.array_equal(mean,bmean) and np.array_equal(scale,bscale)
    bz=parent.predict(bm,xx,owner,mean,scale);be=np.square((bz.astype(np.float64)-y)/scale[owner]);bt=np.stack([be[g].mean(0) for g in groups]);assert np.array_equal(bt,np.asarray(baseline['training_normalized_mse_per_owner_axis']))
    immutable(out/'fit-d3.json',dict(status='complete',registration=bind(REG),dataset=ds,cell='neighborhood',dimension=3,width=128,depth=2,parameters=1845296,successful_updates=horizon,
        weights=bind(weights),normalization=bind(norm),targets=target_binding,pair_targets=bind(tp),initial_parameter_hashes=initial,exact_baseline_initialization=True,
        training_normalized_mse_per_owner_axis=train.tolist(),baseline_training_mse_per_owner_axis=bt.tolist(),training_rows_per_owner=[len(g) for g in groups],
        training_pair_diagnostics=pair_diagnostic(z,groups,bank0,scale),baseline_pair_diagnostics=pair_diagnostic(bz,groups,bank0,scale),
        sampling_group_row_hashes=[truth.array_sha256(np.asarray(target['training_ids'][g],np.int64)) for g in groups],
        learning_curve=curve,baseline_training_summary_exact=True,final_reload_exact=True,
        objective='Original normalizedMSE +.01 directnative-coordinate teacherlocal-order BCE, equalparentmeans summed. Twofixedtrainingpairs perrow, oneindependentlysampled perqueryupdate. SameoriginalquerydrawRNG, extra768rows/headtrainingcomputations, not equalFLOP.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/'fit-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),fit=bind(out/'fit-d3.json'),optimizer_checkpoint=bind(checkpoint),resume_qualification=bind(QUAL),completed_utc=now()));source.close()


def project(ds):
    r=registry();job=next(j['id'] for j in r['stages'] if j['action']=='fit' and j['dataset']==ds)
    receipt=ROOT/'jobs'/job/'receipt.json'
    if not receipt.exists() or read(receipt)['status']!='complete':
        immutable(directory(ds)/'projection-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No completed bounded fit stage',completed_utc=now()));return
    clone(prior.project,registry=registry,directory=directory,cell_dir=cell_dir,CELLS=CELLS,REG=REG,source_state=source_state,load_model=load_model)(ds)


def evaluate(action,ds):
    def record(path,value):
        if Path(path).name=='movement.json':value=dict(value,declared_dimension_scope='H41native3Donly; originalH21second dimension not required.')
        immutable(path,value)
    clone(prior.evaluate,registry=registry,cell_dir=cell_dir,REG=REG,immutable=record)(action,ds,'neighborhood')


def compare(ds):
    def record(path,value):
        if Path(path).name=='contrasts.json':value=dict(value,scope='One directlocal-orderobjective versusH25, withsameteacher/labels/function/initialization/querydraws/horizon. Additionalpairconstraints andcompute, no objective/depthinteraction, learnedscale sharing, fit/drawreplication orconfirmation.')
        immutable(path,value)
    clone(prior.compare,registry=registry,directory=directory,cell_dir=cell_dir,CELLS=CELLS,REG=REG,immutable=record)(ds)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
