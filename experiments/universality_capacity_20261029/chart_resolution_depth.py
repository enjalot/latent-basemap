"""H37 independent resolution-weighted objective and nearly matched-size depth controls."""
from .common import *
from . import chart_supervision as prior
from .reference_identity_cache import clone
from experiments.universality_capacity_20261028 import profiles, sources
from experiments.benchmark_20261019 import truth
from .window_population_evaluate import pair, feature_names
from .hierarchy_seams import features
import numpy as np
import scipy
from scipy.spatial import cKDTree
import io
import math
import resource
import sys
import time
import types

parent=prior.parent
evaluation=prior.evaluation
REG=ROOT/'registrations/hierarchy-chart-resolution-depth-v1.json'
QUAL=ROOT/'reports/hierarchy-chart-resolution-depth-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-chart-resolution-depth-enrollment-v1.json'
EXPERIMENT='UC-B2-H37-chart-resolution-depth-v1'
CELLS={'resolution':dict(width=128,depth=2,updates=16384,seconds=1200,disk=.043),
       'depth':dict(width=115,depth=3,updates=16384,seconds=1200,disk=.043)}
TRAIN_COUNT=1000000
STUDENT_COUNT=737856


def directory(ds):return ROOT/'hierarchy'/ds/'chart-resolution-depth-v1'
def cell_dir(ds,cell):assert cell in CELLS;return directory(ds)/cell
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    assert r['cells']==CELLS
    return r


def source_state(ds,count=TRAIN_COUNT):
    assert count in (parent.SMALL,TRAIN_COUNT)
    return clone(parent.source_state,registry=registry,directory=directory,LARGE=count)(ds)


def radius_weights(z):
    """Self-excluded 15th radius; zero-distance ties do not need a chosen identity."""
    z=np.asarray(z,np.float64);assert z.ndim==2 and z.shape[1]==3 and len(z)>16 and np.isfinite(z).all()
    tree=cKDTree(z);distance,index=tree.query(z,k=16,eps=0,workers=1)
    assert np.isfinite(distance).all() and (distance[:,0]==0).all()
    radius2=np.square(z-z[index[:,-1]]).sum(1)
    positive=radius2[radius2>0];assert len(positive), 'No positive teacher radius in this window'
    median=float(np.median(positive));raw=median/np.maximum(radius2,median*1e-6)
    clipped=np.clip(raw,1/16,16);weight=(clipped/clipped.mean(dtype=np.float64)).astype(np.float32)
    assert np.isfinite(weight).all() and (weight>0).all()
    stats=dict(rows=len(z),positive_radius_median_squared=median,zero_radius_rows=int((radius2==0).sum()),
        low_clip_rows=int((raw<1/16).sum()),high_clip_rows=int((raw>16).sum()),
        quantile_levels=[0,.1,.5,.9,.95,.99,1],radius_squared_quantiles=np.quantile(radius2,[0,.1,.5,.9,.95,.99,1]).tolist(),
        weight_quantiles=np.quantile(weight,[0,.1,.5,.9,.95,.99,1]).tolist(),weight_mean=float(weight.mean(dtype=np.float64)),
        effective_rows=float(weight.sum(dtype=np.float64)**2/np.square(weight.astype(np.float64)).sum()),
        radius_float64_sha256=parent.atlas.sha_bytes(radius2))
    return radius2,weight,stats


def radius_oracle(z,radius2,positions):
    z=np.asarray(z,np.float64);values=[]
    for i in positions:
        d=np.square(z-z[i]).sum(1);d[i]=np.inf;expected=float(np.partition(d,14)[14])
        np.testing.assert_allclose(radius2[i],expected,rtol=2e-12,atol=2e-14)
        values.append(dict(position=int(i),tree_radius_squared=float(radius2[i]),dense_radius_squared=expected))
    return dict(self_exclusion=True,complete_dense_witnesses=values,rtol=2e-12,atol=2e-14,
        scope='Training-weight construction only; scientific quality ranks keep their existing exact oracle.')


def network(depth=2,width=128):
    if depth==2:
        assert width==128
        return parent.network(3,width=width)
    assert depth==3 and width==115
    torch=parent.configure()
    class Deeper(torch.nn.Module):
        def __init__(self):
            super().__init__();layers=[(768,width),(width,width),(width,width),(width,3)]
            for i,(a,b) in enumerate(layers,1):
                self.register_parameter('w'+str(i),torch.nn.Parameter(torch.empty(16,a,b,device='cuda')))
                self.register_parameter('b'+str(i),torch.nn.Parameter(torch.empty(16,b,device='cuda')))
            generator=torch.Generator(device='cuda').manual_seed(42)
            for i,(a,b) in enumerate(layers,1):
                with torch.no_grad():
                    getattr(self,'w'+str(i)).uniform_(-1/math.sqrt(a),1/math.sqrt(a),generator=generator)
                    getattr(self,'b'+str(i)).uniform_(-1/math.sqrt(a),1/math.sqrt(a),generator=generator)
        def forward(self,x):
            for i in (1,2,3):
                x=torch.nn.functional.gelu(torch.bmm(x,getattr(self,'w'+str(i)))+getattr(self,'b'+str(i))[:,None,:],approximate='none')
            return torch.bmm(x,self.w4)+self.b4[:,None,:]
    return Deeper()


def objective(pred,target,weights=None):
    error=(pred-target).square()
    if weights is not None:error=error*weights[:,:,None]
    per_owner=error.mean((1,2))
    return per_owner,per_owner.sum()


def qualify():
    registry();torch=parent.configure();rng=np.random.default_rng(301037)
    z=rng.normal(size=(300,3)).astype(np.float32);z[:32]=z[0]
    rad,w,stat=radius_weights(z);oracle=radius_oracle(z,rad,np.r_[0:35,299])
    permutation=rng.permutation(len(z));rr,ww,_=radius_weights(z[permutation])
    np.testing.assert_allclose(rr,rad[permutation],rtol=2e-12,atol=2e-14)
    np.testing.assert_allclose(ww,w[permutation],rtol=1e-6,atol=0)
    data=torch.as_tensor(rng.normal(size=(16,277,768)).astype(np.float32),device='cuda')
    labels=torch.as_tensor(rng.normal(size=(16,277,3)).astype(np.float32),device='cuda')
    records=[]
    for depth,width in ((2,128),(3,115)):
        def new():
            m=network(depth,width);o=torch.optim.Adam(m.parameters(),lr=.001);g=torch.Generator(device='cuda').manual_seed(301021)
            return m,o,g
        def steps(m,o,g,begin,end,weighted):
            for step in range(begin,end):
                ix=torch.randint(277,(16,256),device='cuda',generator=g);owner=torch.arange(16,device='cuda')[:,None]
                x,y=data[owner,ix],labels[owner,ix];o.zero_grad(set_to_none=True)
                weights=(torch.ones((16,256),device='cuda') if weighted=='ones' else 1+(ix%7).float()/7 if weighted=='varying' else None)
                _,loss=objective(m(x),y,weights)
                lr=.00001+.5*(.001-.00001)*(1+math.cos(math.pi*step/8))
                for group in o.param_groups:group['lr']=lr
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);o.step()
        m,o,g=new();steps(m,o,g,0,4,'varying' if depth==2 else None)
        buffer=io.BytesIO();torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=g.get_state()),buffer)
        steps(m,o,g,4,8,'varying' if depth==2 else None)
        other,oo,gg=new();buffer.seek(0);state=torch.load(buffer,map_location='cpu',weights_only=False)
        other.load_state_dict(state['model']);oo.load_state_dict(state['optimizer']);gg.set_state(state['rng'].cpu())
        steps(other,oo,gg,4,8,'varying' if depth==2 else None)
        assert all(torch.equal(v,other.state_dict()[k]) for k,v in m.state_dict().items())
        for k,v in o.state_dict()['state'].items():
            assert all(torch.equal(x,oo.state_dict()['state'][k][n]) for n,x in v.items())
        assert torch.equal(g.get_state(),gg.get_state())
        flat=data.cpu().numpy().reshape(-1,768);owners=np.repeat(np.arange(16),277);mean=np.zeros((16,3));scale=np.ones((16,3))
        result=parent.predict(m,flat,owners,mean,scale)
        for ix in (np.arange(len(flat)-1,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
            assert np.array_equal(result[ix],parent.predict(other,flat[ix],owners[ix],mean,scale))
        if depth==2:
            a,ao,ag=new();b,bo,bg=new();steps(a,ao,ag,0,8,None);steps(b,bo,bg,0,8,'ones')
            assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
            old=parent.network(3,width=128);initial=network(2,128)
            assert all(torch.equal(v,initial.state_dict()[k]) for k,v in old.state_dict().items())
        records.append(dict(depth=depth,width=width,parameters=sum(p.numel() for p in m.parameters()),
            full_precision_resume_model_optimizer_rng_exact=True,canonical_reverse_singleton_duplicate_reload_exact=True,
            uniform_weight_control_exact=(True if depth==2 else None)))
    assert [v['parameters'] for v in records]==[1845296,1847408]
    immutable(QUAL,dict(status='passed',registration=bind(REG),records=records,density_radius_oracle=oracle,
        duplicate_zero_radius_case=True,radius_permutation_agrees=True,scope='Numerical fixtures only; no scientific fit/draw replication.',completed_utc=now()))


def weights(ds):
    start=time.monotonic();r=registry();out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    target=read(checked(r['targets'][ds]));a=np.load(checked(target['targets']));owner=a['owner'];y=a['d3']
    assert y.shape==(STUDENT_COUNT,3) and a['training_ids'].shape==(STUDENT_COUNT,)
    source=sources.Source(ds);assert bind(source.role_path)==r['source_roles'][ds]
    support=source.role('train_A_1000000',TRAIN_COUNT);ref=source.role('reference_clean',4000000)
    assert np.array_equal(a['training_ids'],support.ids[parent.SMALL:])
    components=np.load(checked(r['components'][ds]),mmap_mode='r');families=components[support.rows]
    pre=read(checked(r['inputs'][ds]['support_prepare']));assert source.source_bindings==pre['source_bindings'];roles=np.load(checked(pre['roles']))
    assert not np.intersect1d(families,components[ref.rows]).size and not np.intersect1d(families,roles['query_families']).size
    groups=[np.flatnonzero(owner==i) for i in range(16)];order=sorted(range(16),key=lambda i:(-len(groups[i]),i))
    radius=np.empty(len(y),np.float32);weight=np.empty(len(y),np.float32);records=[]
    for count,i in enumerate(order):
        ix=groups[i];tick=time.monotonic();rad,w,record=radius_weights(y[ix]);ids=a['training_ids'][ix]
        witnesses=np.argsort(ids,kind='stable')[np.linspace(0,len(ix)-1,32,dtype=int)]
        oracle=radius_oracle(y[ix],rad,witnesses);elapsed=time.monotonic()-tick
        if count==0:
            forecast=4*elapsed*15+30;remaining=600-(time.monotonic()-start)
            immutable(out/'weights-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),
                largest_owner=i,pilot_seconds=elapsed,forecast_remaining_seconds=forecast,available_seconds=remaining,
                formula='4*largest-window full radius-and-oracle time*15+30',created_utc=now()))
            assert forecast<remaining
        radius[ix]=rad.astype(np.float32);weight[ix]=w;records.append(dict(owner=i,**record,oracle=oracle,elapsed_seconds=elapsed))
    p=out/'weights.npz';np.savez_compressed(p,weights=weight,teacher_radius_squared=radius)
    with np.load(p) as loaded:
        assert np.array_equal(weight,loaded['weights']) and np.array_equal(radius,loaded['teacher_radius_squared'])
    immutable(out/'weights.json',dict(status='complete',registration=bind(REG),dataset=ds,arrays=bind(p),targets=r['targets'][ds],
        training_ids_sha256=truth.array_sha256(np.asarray(a['training_ids'],np.int64)),owners_sha256=parent.atlas.sha_bytes(owner),
        windows=records,source_family_exclusions=True,scipy_version=scipy.__version__,numpy_version=np.__version__,
        recipe='Within each window, native teacher-coordinate self-excluded15th radius squared; median positive radius squared divided by max(radius2,median*1e-6), clip[1/16,16], normalize weights to mean1 thenfloat32. Retained radii float32; fullfloat64 radii hashes and dense witnesses retained. Training labels only, no query or reference geometry used.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def load_model(path):
    torch=parent.configure();f=read(path);model=network(f.get('depth',2),f['width'])
    model.load_state_dict(torch.load(checked(f['weights']),map_location='cpu',weights_only=True));norm=np.load(checked(f['normalization']))
    return model,norm['mean'],norm['scale']


def fit(ds,cell):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';config=CELLS[cell];out=cell_dir(ds,cell);out.mkdir(parents=True,exist_ok=True)
    weight_path=directory(ds)/'weights.json'
    weight_job=next(j['id'] for j in r['stages'] if j['action']=='weights' and j['dataset']==ds)
    weight_receipt=ROOT/'jobs'/weight_job/'receipt.json'
    if cell=='resolution' and (not weight_path.exists() or not weight_receipt.exists() or read(weight_receipt)['status']!='complete'):
        immutable(out/'fit-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No qualified density-weight artifact. Independent depth fit is not gated by this failure.',completed_utc=now()));return
    torch=parent.configure();_,_,_,pre,state,source,support,x=source_state(ds);target_binding=r['targets'][ds]
    target=np.load(checked(read(checked(target_binding))['targets']));owner=target['owner'];y=target['d3'];xx=x[parent.SMALL:]
    assert np.array_equal(target['training_ids'],support.ids[parent.SMALL:]) and len(xx)==STUDENT_COUNT
    groups=[np.flatnonzero(owner==i) for i in range(16)];assert all(len(g)>=256 for g in groups)
    baseline=read(checked(r['baseline_fits'][ds]));norm_old=np.load(checked(baseline['normalization']));mean,scale=norm_old['mean'],norm_old['scale']
    norm=out/'normalization-d3.npz';np.savez_compressed(norm,mean=mean,scale=scale)
    if cell=='resolution':
        wm=read(weight_path);assert wm['targets']==target_binding and wm['training_ids_sha256']==truth.array_sha256(np.asarray(target['training_ids'],np.int64))
        assert wm['owners_sha256']==parent.atlas.sha_bytes(owner);weight=np.load(checked(wm['arrays']))['weights']
    else:weight=np.ones(len(y),np.float32)
    data=[torch.as_tensor(xx[g],device='cuda') for g in groups]
    labels=[torch.as_tensor(((y[g].astype(np.float64)-mean[i])/scale[i]).astype(np.float32),device='cuda') for i,g in enumerate(groups)]
    weight_tensors=[torch.as_tensor(weight[g],device='cuda') for g in groups]
    model=network(config['depth'],config['width']);parameters=sum(p.numel() for p in model.parameters())
    assert parameters==(1845296 if cell=='resolution' else 1847408)
    initial={k:parent.atlas.sha_bytes(v.detach().cpu().numpy()) for k,v in model.state_dict().items()}
    if cell=='resolution':assert initial==baseline['initial_parameter_hashes']
    opt=torch.optim.Adam(model.parameters(),lr=.001);gen=torch.Generator(device='cuda').manual_seed(301021)
    horizon=config['updates'];curve=[];checkpoint=out/'checkpoint-d3.pt';fitstart=time.monotonic()
    def save(step):
        tmp=checkpoint.with_suffix('.tmp');torch.save(dict(step=step,horizon=horizon,width=config['width'],depth=config['depth'],
            model=model.state_dict(),optimizer=opt.state_dict(),rng=gen.get_state(),registration=bind(REG),targets=target_binding,
            normalization=bind(norm),density_weights=bind(weight_path) if cell=='resolution' else None),tmp);os.replace(tmp,checkpoint)
    for step in range(horizon):
        ix=[torch.randint(len(g),(256,),generator=gen,device='cuda') for g in groups]
        batch=torch.stack([v[j] for v,j in zip(data,ix)]);target_batch=torch.stack([v[j] for v,j in zip(labels,ix)])
        wb=torch.stack([v[j] for v,j in zip(weight_tensors,ix)]) if cell=='resolution' else None
        lr=.00001+.5*(.001-.00001)*(1+math.cos(math.pi*step/horizon))
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True);pred=model(batch);per_owner,loss=objective(pred,target_batch,wb)
        assert bool(torch.isfinite(loss));loss.backward();gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        assert bool(torch.isfinite(gradient));opt.step()
        if step==63:
            torch.cuda.synchronize();pilot=time.monotonic()-fitstart;save(64);forecast=4*pilot*(horizon-64)/64+90
            remaining=config['seconds']-(time.monotonic()-start)
            immutable(out/'fit-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),
                first64_update_seconds=pilot,forecast_remaining_seconds=forecast,available_seconds=remaining,
                formula='4*actualfirst64update time*remainingupdates/64+90; pilot counts in horizon',created_utc=now()));assert forecast<remaining
        if (step+1)%256==0:
            torch.cuda.synchronize();plain=(pred-target_batch).square().mean((1,2))
            curve.append(dict(update=step+1,objective_per_owner=per_owner.detach().cpu().tolist(),normalized_mse_per_owner=plain.detach().cpu().tolist(),learning_rate=lr,gradient_norm=float(gradient)))
            write(out/'fit-live.json',dict(status='running',updates=step+1,horizon=horizon,last=curve[-1],updated_utc=now()))
        if (step+1)%1024==0:save(step+1)
    z=parent.predict(model,xx,owner,mean,scale);error=np.square((z.astype(np.float64)-y)/scale[owner])
    train=np.stack([error[g].mean(0) for g in groups]);weighted=np.array([(error[g].mean(1)*weight[g]).mean() for g in groups])
    weights_path=out/'model-d3.pt';torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},weights_path)
    other=network(config['depth'],config['width']);other.load_state_dict(torch.load(weights_path,map_location='cpu',weights_only=True))
    assert np.array_equal(z[:256],parent.predict(other,xx[:256],owner[:256],mean,scale))
    base,base_mean,base_scale=load_model(checked(r['baseline_fits'][ds]));assert np.array_equal(mean,base_mean) and np.array_equal(scale,base_scale)
    bz=parent.predict(base,xx,owner,mean,scale);be=np.square((bz.astype(np.float64)-y)/scale[owner]);bt=np.stack([be[g].mean(0) for g in groups])
    assert np.array_equal(bt,np.asarray(baseline['training_normalized_mse_per_owner_axis']))
    immutable(out/'fit-d3.json',dict(status='complete',registration=bind(REG),dataset=ds,cell=cell,dimension=3,
        width=config['width'],depth=config['depth'],parameters=parameters,successful_updates=horizon,weights=bind(weights_path),normalization=bind(norm),
        targets=target_binding,initial_parameter_hashes=initial,learning_curve=curve,training_normalized_mse_per_owner_axis=train.tolist(),
        weighted_training_mse_per_owner=weighted.tolist(),baseline_training_mse_per_owner_axis=bt.tolist(),
        baseline_weighted_training_mse_per_owner=[float((be[g].mean(1)*weight[g]).mean()) for g in groups],
        training_rows_per_owner=[len(g) for g in groups],density_weights=bind(weight_path) if cell=='resolution' else None,
        mean_exposures_per_training_row=[horizon*256/len(g) for g in groups],baseline_training_summary_exact=True,final_reload_exact=True,
        architecture=f'16 independent 768→'+('128→128' if cell=='resolution' else '115→115→115')+'→3 exactGELU heads; no learned scale sharing.',
        scope='Same737856teacher labels, normalization,16384updates,balanced256samples/owner,RNG301021,Adam/cosine/clip asH25. Resolution changes only fixed training-point loss weights; depth changes architecture at+0.11445%parameters, with originalMSE. No combined arm or objective-by-depth interaction.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/'fit-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),fit=bind(out/'fit-d3.json'),
        optimizer_checkpoint=bind(checkpoint),resume_qualification=bind(QUAL),checkpoint_scope='Final model/Adam/RNG retained; real restart requires a new bounded execution identity.',completed_utc=now()));source.close()


def project(ds):
    start=time.monotonic();r=registry();out=directory(ds);models={cell:load_model(cell_dir(ds,cell)/'fit-d3.json') for cell in CELLS if (cell_dir(ds,cell)/'fit-d3.json').exists()}
    if not models:immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No valid fit afterindependentboundedattempts',completed_utc=now()));return
    _,_,inp,pre,state,source,support,x=source_state(ds,parent.SMALL);role=np.load(checked(pre['roles']));q,pos,_=parent.atlas.query_pack(ds,parent.atlas.registry());qx=q['vectors'][pos];qi=q['ids'][pos];rp=np.load(checked(read(checked(inp['root_projection']))['arrays']));qo,ro=rp['query_owner'],rp['reference_owner'][:parent.REFERENCES];ref=source.role('reference_clean',parent.REFERENCES);assert np.array_equal(ref.ids,role['reference_ids'][:parent.REFERENCES]) and np.array_equal(qi,role['query_ids'])
    def request(v,owners):return {c:parent.predict(m,v,owners,mean,scale) for c,(m,mean,scale) in models.items()}
    bulk=np.tile(np.arange(4096,5120),16);times=[]
    for repeat in range(2):
        tick=time.monotonic();z=request(qx[bulk],qo[bulk]);times.append(time.monotonic()-tick)
        if repeat:
            for c in z:assert np.array_equal(z[c],previous[c])
        previous=z
    old_io=read(checked(inp['root_projection']))['source_read_seconds'];forecast=4*times[-1]*(parent.REFERENCES+len(qi))/len(bulk)+2*old_io/4+120;remaining=600-(time.monotonic()-start);immutable(out/'projection-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),cold_warm_seconds=times,inherited4m_source_seconds=old_io,forecast_remaining_seconds=forecast,available_seconds=remaining,formula='4*warm16384allavailablemodels*(1M+5120)/16384+2*old4MsourceIO/4+120',created_utc=now()));assert forecast<remaining
    qz=request(qx,qo)
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
        z=request(qx[ix],qo[ix])
        for c in z:assert np.array_equal(z[c],qz[c][ix])
    rm={c:np.empty((parent.REFERENCES,3),np.float32) for c in models};order=np.argsort(ref.rows,kind='stable');load_s=predict_s=0.;digest=hashlib.sha256()
    for begin in range(0,len(ref),20000):
        ix=order[begin:begin+20000];tick=time.monotonic();v=ref[ix];load_s+=time.monotonic()-tick;digest.update(ix.tobytes());digest.update(v.tobytes());tick=time.monotonic();z=request(v,ro[ix]);predict_s+=time.monotonic()-tick
        for c in z:rm[c][ix]=z[c]
        if begin%200000==0:write(out/'projection-live.json',dict(status='running',rows_completed=begin+len(ix),source_read_seconds=load_s,prediction_seconds=predict_s,updated_utc=now()))
    ix=np.array([0,len(ref)-1,0]);z=request(ref[ix],ro[ix]);sibling=request(qx,qo^1);records=[]
    for c in models:
        assert np.array_equal(z[c],rm[c][ix]);folder=cell_dir(ds,c);path=folder/'projection.npz';arrays=dict(queries_d3=qz[c],reference_d3=rm[c],queries_d3_sibling=sibling[c]);np.savez_compressed(path,**arrays)
        with np.load(path) as loaded:
            for k,v in arrays.items():assert np.array_equal(loaded[k],v)
        p=folder/'projection.json';immutable(p,dict(status='complete',registration=bind(REG),dataset=ds,cell=c,arrays=bind(path),fits={'d3':bind(folder/'fit-d3.json')},available_dimensions=[3],reference_ids_sha256=truth.array_sha256(np.asarray(ref.ids,np.int64)),query_ids_sha256=truth.array_sha256(np.asarray(qi,np.int64)),source_stream_sha256=digest.hexdigest(),source_read_seconds_shared=load_s,prediction_seconds_all_models=predict_s,source_pca_verified_rows=source.verified_rows,canonical_shape=[16,256,768],reverse_singleton_duplicate_reload_reference_witness_exact=True,scope='Shared sourcepass chargedonce; exactoldroot/owners inherited. No refitwitharrivals.',completed_utc=now()));records.append(bind(p))
    immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='complete' if len(models)==len(CELLS) else 'partial',registration=bind(REG),projections=records,source_read_seconds=load_s,prediction_seconds=predict_s,elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()

def evaluate(action,ds,cell):
    assert action in ('score','movement');r=registry();out=cell_dir(ds,cell);out.mkdir(parents=True,exist_ok=True)
    if not (out/'projection.json').exists():immutable(out/(action+'-attempt.json'),dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No valid cellprojection',completed_utc=now()));return
    adapter=types.SimpleNamespace(registry=registry,directory=lambda ds:cell_dir(ds,cell),REG=REG,REFERENCES=parent.REFERENCES,atlas=parent.atlas,base=parent.base,geometry=parent.geometry,ROOT_SUPPORT=parent.ROOT_SUPPORT)
    def record(path,value):
        if Path(path).name=='movement.json' and 'metric_order' in value:
            assert all(k.startswith('d3_') for k in value['metric_order']);value=dict(value,scientific_status='complete',declared_dimension_scope='Native3D only; both originalH21dimensions are not a requirement ofH37.')
        immutable(path,value)
    meta=clone(evaluation.metadata,study=adapter);function=clone(getattr(evaluation,action),study=adapter,metadata=meta,immutable=record)
    if action=='score':function(ds,3)
    else:function(ds)
    result=out/('d3-profile.json' if action=='score' else 'movement.json');immutable(out/(action+'-attempt.json'),dict(status='complete',scientific_status='complete',registration=bind(REG),result=bind(result),scope='Same originalH21 numerical evaluation bytecode inprivate namespace; onlycelloutputnamespace/registration supplied.',completed_utc=now()))


def compare(ds):
    r=registry();out=directory(ds);data={};bindings={};missing=[];comparisons=[];fidelities=[];diagnostics=[]
    paths={'baseline':checked(r['baseline_profiles'][ds]),'teacher':checked(r['inputs'][ds]['baseline_profiles']['d3'])}
    paths.update({cell:cell_dir(ds,cell)/'d3-profile.json' for cell in CELLS})
    for key,p in paths.items():
        if p.exists():
            data[key]=dict(np.load(checked(read(p)['per_query'])));bindings[key]=bind(p)
    for cell in CELLS:
        for control in ('baseline','teacher'):
            name=cell+'_minus_'+control
            if cell not in data:
                missing.append(name);continue
            a,b=data[control],data[cell];pair(a,b);assert np.array_equal(a['eligible_reference_count'],b['eligible_reference_count'])
            delta=features(b)-features(a);fam=a['query_families'];cohorts=dict(all=np.arange(len(fam)),
                source_boundary=np.flatnonzero(a['boundary']),source_interior=np.flatnonzero(~a['boundary']),
                overview_boundary=np.flatnonzero(a['overview_boundary']),overview_interior=np.flatnonzero(~a['overview_boundary']))
            cohorts.update({f'overview_window_{i}':np.flatnonzero(a['query_owner']==i) for i in range(16)})
            gs={k:profiles.mean_intervals(delta[ix],fam[ix]) for k,ix in cohorts.items() if len(ix)>=30};ci=np.asarray(gs['all']['ci95_percentile'])
            gate=dict(B15_noninferiority=bool(ci[0,0]>=-.005),B250_noninferiority=bool(ci[1,0]>=-.005),B2000_noninferiority=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01)) if control=='teacher' else dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))
            comparisons.append(dict(name=name,inputs={control:bindings[control],cell:bindings[cell]},groups=gs,registered_utility=gate,primary=control=='baseline'))
    teacher=data['teacher'];inp=r['inputs'][ds];pre=read(checked(inp['support_prepare']));roles=np.load(checked(pre['roles']));selected=roles['selected_positions']
    assert np.array_equal(teacher['query_ids'],roles['query_ids'][selected])
    raw_teacher=np.load(checked(read(checked(inp['teacher_projection_d3']))['arrays']))['queries_dense'][selected].astype(np.float64)
    radius=np.sqrt(teacher['map_top15_distance_squared'][:,-1]);valid=radius>0
    baseline_queries=np.load(checked(r['retained_baseline_queries'][ds]))['queries_d3'][selected]
    for cell in ('baseline',*CELLS):
        if cell not in data:
            continue
        v=data[cell];pair(teacher,v);fam=v['query_families'];owner=v['query_owner']
        p=checked(r['baseline_fits'][ds]) if cell=='baseline' else cell_dir(ds,cell)/'fit-d3.json';fit_record=read(p)
        norm=np.load(checked(fit_record['normalization']));scale=norm['scale'][owner]
        query=baseline_queries if cell=='baseline' else np.load(checked(read(cell_dir(ds,cell)/'projection.json')['arrays']))['queries_d3'][selected]
        error=np.linalg.norm(query.astype(np.float64)-raw_teacher,axis=1);mse=np.square((query.astype(np.float64)-raw_teacher)/scale).mean(1)
        fidelity=np.array([len(set(a)&set(b))/15 for a,b in zip(teacher['map_top15_reference_positions'],v['map_top15_reference_positions'])])
        values=np.c_[mse,fidelity,error,radius];path=out/(cell+'-fidelity.npz')
        np.savez_compressed(path,query_ids=v['query_ids'],families=fam,owner=owner,features=values,positive_teacher_radius=valid,
            coordinate_error_per_teacher_radius=np.divide(error,radius,out=np.zeros_like(error),where=valid))
        groups={'all':np.arange(len(fam))};groups.update({f'owner_{i}':np.flatnonzero(owner==i) for i in range(16)})
        positive_indices=np.flatnonzero(valid)
        if len(positive_indices):
            order=np.lexsort((v['query_ids'][positive_indices],radius[positive_indices]))
            for k,ix in enumerate(np.array_split(positive_indices[order],4)):
                groups['teacher_radius_quartile_'+str(k)]=ix
        summary={k:profiles.mean_intervals(values[ix],fam[ix]) for k,ix in groups.items() if len(ix)>=30}
        fidelities.append(dict(cell=cell,per_query=bind(path),mean_interval=profiles.mean_intervals(fidelity[:,None],fam)))
        diagnostics.append(dict(cell=cell,feature_names=['normalized_teacher_MSE','teacher_top15_retention','native_coordinate_error','teacher_map15_radius'],
            groups=summary,zero_teacher_radius_queries=int((~valid).sum()),
            coordinate_error_per_teacher_radius_quantiles=np.quantile(error[valid]/radius[valid],[0,.1,.5,.9,.95,.99,1]).tolist() if valid.any() else None,
            quantile_levels=[0,.1,.5,.9,.95,.99,1],scope='Teacher-radius quartiles are descriptive fixed-rule evaluation cohorts, not training weights or model selection. Zero-radius rows excluded only from normalized-radius diagnostics.'))
    immutable(out/'contrasts.json',dict(status='complete',scientific_status='partial' if missing else 'complete',registration=bind(REG),dataset=ds,
        comparisons=comparisons,unavailable=missing,teacher_neighbor_fidelity=fidelities,query_diagnostics=diagnostics,
        feature_names=feature_names(next(iter(data.values()))),
        scope='Two independent primary contrasts against retained H25 broader-supervision baseline. No combined arm, depth-by-objective interaction, learned scale-sharing, fit/draw or confirmation claim.',completed_utc=now()))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
