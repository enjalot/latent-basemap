"""H21: amortize a fixed local attraction function on reserved training inputs."""
from .common import *
from . import local_support as support_study,finer_atlas as base
from experiments.universality_capacity_20261028 import sources
from experiments.benchmark_20261019 import truth
import numpy as np
import time,sys,math

REG=ROOT/'registrations/hierarchy-dense-chart-projector-v1.json'
QUAL=ROOT/'reports/hierarchy-dense-chart-projector-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-dense-chart-projector-enrollment-v1.json'
EXPERIMENT='UC-B2-H21-dense-chart-projector-v1'
ROOT_SUPPORT=65536
SMALL,LARGE,REFERENCES=262144,458752,1000000
STEPS=4096
atlas,geometry,spatial,fast,kernel,arrival=base.atlas,base.geometry,base.spatial,base.fast,base.kernel,base.arrival


def directory(ds):return ROOT/'hierarchy'/ds/'dense-chart-projector-v1'
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def configure():
    import torch
    from basemap.run_controller import require_active_lease
    require_active_lease();torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return torch


def network(dim,width=128,inputs=768):
    torch=configure()
    class Projector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name,a,b in [('w1',inputs,width),('w2',width,width),('w3',width,dim)]:
                self.register_parameter(name,torch.nn.Parameter(torch.empty(16,a,b,device='cuda')))
                self.register_parameter(name.replace('w','b'),torch.nn.Parameter(torch.empty(16,b,device='cuda')))
            generator=torch.Generator(device='cuda').manual_seed(42)
            for name,fan in [('w1',inputs),('b1',inputs),('w2',width),('b2',width),('w3',width),('b3',width)]:
                with torch.no_grad():getattr(self,name).uniform_(-1/math.sqrt(fan),1/math.sqrt(fan),generator=generator)
        def forward(self,x):
            x=torch.nn.functional.gelu(torch.bmm(x,self.w1)+self.b1[:,None,:],approximate='none')
            x=torch.nn.functional.gelu(torch.bmm(x,self.w2)+self.b2[:,None,:],approximate='none')
            return torch.bmm(x,self.w3)+self.b3[:,None,:]
    return Projector()


def predict(model,x,owners,mean,scale):
    """Every forward has shape16x256; singleton/reorder use identical arithmetic."""
    torch=configure();owners=np.asarray(owners);assert x.ndim==2 and len(x)==len(owners) and np.all((owners>=0)&(owners<16));dim=mean.shape[1];out=np.empty((len(x),dim),np.float32);groups=[np.flatnonzero(owners==i) for i in range(16)]
    with torch.inference_mode():
        for begin in range(0,max(map(len,groups)),256):
            buffer=np.zeros((16,256,x.shape[1]),np.float32)
            for i,ix in enumerate(groups):part=ix[begin:begin+256];buffer[i,:len(part)]=x[part]
            z=model(torch.as_tensor(buffer,device='cuda')).cpu().numpy()
            for i,ix in enumerate(groups):
                part=ix[begin:begin+256];out[part]=(z[i,:len(part)].astype(np.float64)*scale[i]+mean[i]).astype(np.float32)
    assert np.isfinite(out).all();return out


def qualify():
    r=registry();torch=configure();rng=np.random.default_rng(301021);x=rng.normal(size=(16*277,19)).astype(np.float32);owner=np.arange(len(x))%16;records=[]
    for dim in (2,3):
        model=network(dim,width=8,inputs=19);opt=torch.optim.Adam(model.parameters(),lr=.001);target=torch.as_tensor(rng.normal(size=(16,256,dim)).astype(np.float32),device='cuda');batch=torch.as_tensor(x[:4096].reshape(16,256,19),device='cuda')
        for _ in range(4):opt.zero_grad(set_to_none=True);loss=(model(batch)-target).square().mean();loss.backward();opt.step()
        mean=rng.normal(size=(16,dim));scale=np.exp(rng.normal(size=(16,dim)));z=predict(model,x,owner,mean,scale)
        for ix in (np.arange(len(x)-1,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):assert np.array_equal(z[ix],predict(model,x[ix],owner[ix],mean,scale))
        path=ROOT/'reports'/f'chart-projector-fixture-d{dim}.pt';torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},path);other=network(dim,width=8,inputs=19);other.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));assert np.array_equal(z,predict(other,x,owner,mean,scale))
        records.append(dict(dimensions=dim,trained_fixture_steps=4,reverse_singleton_mixed_duplicate_reload_exact=True,weights=bind(path),canonical_forward_shape=[16,256,19]))
    immutable(QUAL,dict(status='passed',registration=bind(REG),records=records,scope='Small numerical implementation fixture; no scientific replicate or development outcome.',completed_utc=now()))


def source_state(ds):
    r=registry();out=directory(ds);inp=r['inputs'][ds];pre=read(checked(inp['support_prepare']));state=np.load(checked(pre['state']));source=sources.Source(ds);assert bind(source.role_path)==r['source_roles'][ds] and source.source_bindings==pre['source_bindings'];support=source.role('train_A_1000000',LARGE);x=support.materialize()
    assert x.shape==(LARGE,768) and np.isfinite(x).all() and atlas.sha_bytes(x[:SMALL])==pre['support_sha256'];return r,out,inp,pre,state,source,support,x


def targets(ds):
    start=time.monotonic();r,out,inp,pre,state,source,support,x=source_state(ds);assert read(QUAL)['status']=='passed';out.mkdir(parents=True,exist_ok=True);layouts={d:np.load(checked(read(checked(inp[f'teacher_fit_d{d}']))['coordinates'])) for d in (2,3)};candidates=state['negative_candidates'];qi=support.ids[SMALL:]
    root=state['root_training'][:ROOT_SUPPORT];extra_root=np.empty((LARGE-SMALL,2),np.float32)
    components=np.load(PREV/'data'/ds/'components.u32.npy',mmap_mode='r');families=components[support.rows];role=np.load(checked(pre['roles']));reference=source.role('reference_clean',4000000)
    assert not np.intersect1d(families,components[reference.rows]).size and not np.intersect1d(families,role['query_families']).size
    for begin in range(SMALL,LARGE,20000):
        nn,dd=fast.nearest(x[begin:begin+20000],x[:ROOT_SUPPORT],support.ids[begin:begin+20000],support.ids[:ROOT_SUPPORT]);extra_root[begin-SMALL:begin-SMALL+20000]=geometry.interpolation(root,nn,dd)
    owners=(spatial.route(extra_root,state,4)-16).astype(np.uint8);ix=np.r_[SMALL,SMALL+31,LARGE-1,SMALL];nn,dd=fast.nearest(x[ix],x[:ROOT_SUPPORT],support.ids[ix],support.ids[:ROOT_SUPPORT]);assert np.array_equal(geometry.interpolation(root,nn,dd),extra_root[ix-SMALL])
    def teacher(v,ids,label):
        nn,dd=base.local_search(x[:SMALL],v,support.ids[:SMALL],ids,state['training_owner'][:SMALL],label)
        return {d:kernel.place(z,nn,dd,label,candidates,r['kernel']['a'],r['kernel']['b'],0.) for d,z in layouts.items()}
    count=16384;times=[]
    for repeat in range(2):
        tick=time.monotonic();v=teacher(x[SMALL:SMALL+count],qi[:count],owners[:count]);times.append(time.monotonic()-tick)
        if repeat:
            for d in v:assert np.array_equal(v[d][0],previous[d][0]) and np.array_equal(v[d][1],previous[d][1])
        previous=v
    forecast=4*times[-1]*(LARGE-SMALL)/count+120;bound=r['target_seconds'];immutable(out/'target-cost.json',dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',cold_seconds=times[0],warm_seconds=times[-1],forecast_remaining_seconds=forecast,bound_seconds=bound,formula='4*warm16384both-dimension teacher insertion*(458752-262144)/16384+120; source loading and added-training root placement already charged',created_utc=now()));assert forecast<bound-(time.monotonic()-start)
    values={d:np.empty((LARGE-SMALL,d),np.float32) for d in (2,3)};stats={d:np.empty((LARGE-SMALL,9),np.float64) for d in (2,3)}
    for begin in range(0,len(qi),20000):
        val=teacher(x[SMALL+begin:SMALL+begin+20000],qi[begin:begin+20000],owners[begin:begin+20000])
        for d in val:values[d][begin:begin+20000],stats[d][begin:begin+20000]=val[d]
    ix=np.r_[31:0:-1,0,len(qi)-1,0];v=teacher(x[SMALL+ix],qi[ix],owners[ix])
    for d in v:assert np.array_equal(v[d][0],values[d][ix]) and np.array_equal(v[d][1],stats[d][ix])
    path=out/'targets.npz';np.savez_compressed(path,**{f'd{d}':v for d,v in values.items()},training_ids=qi,owner=owners,root_coordinates=extra_root)
    immutable(out/'targets.json',dict(status='complete',registration=bind(REG),dataset=ds,targets=bind(path),support_prepare=inp['support_prepare'],teacher_fits={f'd{d}':inp[f'teacher_fit_d{d}'] for d in (2,3)},teacher_unique_support=SMALL,additional_student_inputs=LARGE-SMALL,total_unique_source_exposure=LARGE,teacher_kernel=r['kernel'],independent_targets_reorder_duplicate_exact=True,
        teacher_optimizer_statistics={f'd{d}':arrival.statistics(stats[d]) for d in stats},source_pca_verified_rows=source.verified_rows,source_roles='ReservedA rows262144:458752 only, disjoint from262144teacher IDs; all458752training-family exclusions fromquery/reference roles verified anew. No query/reference outcome enters regression targets.',scope='Actual32step teacher insertion function on extra training inputs, not identity consistency on fitted teacher coordinates. Original overview/routing used unchanged.',elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def fit(ds,dim):
    start=time.monotonic();dim=int(dim);r=registry();out=directory(ds)
    if not (out/'targets.json').exists():immutable(out/f'fit-d{dim}-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No valid teacher-target construction after bounded attempt',completed_utc=now()));return
    torch=configure();r,out,inp,pre,state,source,support,x=source_state(ds);target=np.load(checked(read(out/'targets.json')['targets']));owner=target['owner'];y=target[f'd{dim}'];assert np.array_equal(target['training_ids'],support.ids[SMALL:]);xx=x[SMALL:];groups=[np.flatnonzero(owner==i) for i in range(16)];assert all(len(g)>=256 for g in groups)
    mean=np.stack([y[g].astype(np.float64).mean(0) for g in groups]);scale=np.stack([np.maximum(y[g].astype(np.float64).std(0),1e-6) for g in groups]);norm=out/f'normalization-d{dim}.npz';np.savez_compressed(norm,mean=mean,scale=scale)
    data=[torch.as_tensor(xx[g],device='cuda') for g in groups];labels=[torch.as_tensor(((y[g].astype(np.float64)-mean[i])/scale[i]).astype(np.float32),device='cuda') for i,g in enumerate(groups)];model=network(dim);parameter_count=sum(p.numel() for p in model.parameters());expected=16*((768*128+128)+(128*128+128)+(128*dim+dim));assert parameter_count==expected
    opt=torch.optim.Adam(model.parameters(),lr=.001);generator=torch.Generator(device='cuda').manual_seed(301021);losses=[];initial={k:atlas.sha_bytes(v.detach().cpu().numpy()) for k,v in model.state_dict().items()};checkpoint=out/f'checkpoint-d{dim}.pt';fitstart=time.monotonic()
    def save(step):
        temp=checkpoint.with_suffix('.tmp');torch.save(dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),rng=generator.get_state(),registration=bind(REG),targets=bind(out/'targets.json')),temp);os.replace(temp,checkpoint)
    for step in range(STEPS):
        indices=[torch.randint(len(g),(256,),generator=generator,device='cuda') for g in groups];batch=torch.stack([v[ix] for v,ix in zip(data,indices)]);truths=torch.stack([v[ix] for v,ix in zip(labels,indices)]);lr=.00001+.5*(.001-.00001)*(1+math.cos(math.pi*step/STEPS))
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True);pred=model(batch);per_owner=(pred-truths).square().mean((1,2));loss=per_owner.sum();assert bool(torch.isfinite(loss));loss.backward();normgrad=torch.nn.utils.clip_grad_norm_(model.parameters(),5.);assert bool(torch.isfinite(normgrad));opt.step()
        if step==63:
            torch.cuda.synchronize();pilot=time.monotonic()-fitstart;save(64);forecast=4*pilot*(STEPS-64)/64+90;bound=r['fit_seconds'];immutable(out/f'fit-d{dim}-cost.json',dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',first64_update_seconds=pilot,remaining_updates=STEPS-64,forecast_remaining_seconds=forecast,bound_seconds=bound,formula='4*first64-update mean*remaining updates+90; these64updates are part of4096, no repeated training',created_utc=now()));assert forecast<bound-(time.monotonic()-start)
        if (step+1)%256==0:
            torch.cuda.synchronize();losses.append(dict(update=step+1,normalized_mse_per_owner=per_owner.detach().cpu().tolist(),learning_rate=lr,gradient_norm=float(normgrad)));write(out/f'fit-d{dim}-live.json',dict(status='running',updates=step+1,elapsed_seconds=time.monotonic()-start,last=losses[-1],updated_utc=now()))
        if (step+1)%1024==0:save(step+1)
    z=predict(model,xx,owner,mean,scale);train_mse=np.stack([np.square((z[g].astype(np.float64)-y[g])/scale[i]).mean(0) for i,g in enumerate(groups)]);weights=out/f'model-d{dim}.pt';torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},weights);other=network(dim);other.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True));assert np.array_equal(z[:256],predict(other,xx[:256],owner[:256],mean,scale))
    immutable(out/f'fit-d{dim}.json',dict(status='complete',registration=bind(REG),dataset=ds,dimension=dim,weights=bind(weights),normalization=bind(norm),targets=bind(out/'targets.json'),parameters=parameter_count,architecture='16independent768→128→128→D heads,GELU; no cross-window/scale learnedsharing.',successful_updates=STEPS,rows_per_update_per_owner=256,training_rows_per_owner=[len(g) for g in groups],mean_exposures_per_training_row=[STEPS*256/len(g) for g in groups],initial_parameter_hashes=initial,learning_curve=losses,training_normalized_mse_per_owner_axis=train_mse.tolist(),final_reload_exact=True,
        scope='Train-only coordinate-function regression; output is decoded into originalteacher chart units. Extra196608source inputs count in information exposure. No modelselection, earlystopping, scientificreplication or source-neighbor supervision.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    checkpoint_binding=bind(checkpoint);immutable(out/f'fit-d{dim}-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),fit=bind(out/f'fit-d{dim}.json'),optimizer_checkpoint=checkpoint_binding,checkpoint_scope='Final optimizer/model/RNG state retained. Intermediate atomic checkpoints protect bounded interruptions. Exact resume has not been separately qualified; no continuation authorized.',completed_utc=now()));source.close()


def load_models(ds):
    torch=configure();out=directory(ds);models={}
    for d in (2,3):
        p=out/f'fit-d{d}.json'
        if p.exists():
            f=read(p);m=network(d);m.load_state_dict(torch.load(checked(f['weights']),map_location='cpu',weights_only=True));n=np.load(checked(f['normalization']));models[d]=(m,n['mean'],n['scale'])
    return models


def project(ds):
    start=time.monotonic();r,out,inp,pre,state,source,support,x=source_state(ds);models=load_models(ds)
    if not models:immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No valid learned head after bounded fits',completed_utc=now()));source.close();return
    role=np.load(checked(pre['roles']));q,pos,_=atlas.query_pack(ds,atlas.registry());qx=q['vectors'][pos];qi=q['ids'][pos];assert np.array_equal(qi,role['query_ids']);rp=np.load(checked(read(checked(inp['root_projection']))['arrays']));qo,ro=rp['query_owner'],rp['reference_owner'][:REFERENCES];ref=source.role('reference_clean',REFERENCES);assert np.array_equal(ref.ids,role['reference_ids'][:REFERENCES])
    def request(v,labels):return {d:predict(m,v,labels,mean,scale) for d,(m,mean,scale) in models.items()}
    bulk=np.tile(np.arange(4096,5120),16);times=[]
    for repeat in range(2):
        tick=time.monotonic();z=request(qx[bulk],qo[bulk]);times.append(time.monotonic()-tick)
        if repeat:
            for d in z:assert np.array_equal(z[d],previous[d])
        previous=z
    read_s=read(checked(inp['root_projection']))['source_read_seconds'];forecast=4*times[-1]*(REFERENCES+5120)/len(bulk)+2*read_s/4+120;bound=r['projection_seconds'];immutable(out/'projection-cost.json',dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',cold_seconds=times[0],warm_seconds=times[-1],inherited4m_source_read_seconds=read_s,forecast_remaining_seconds=forecast,bound_seconds=bound,formula='4*warm16384learned-placement*(1M+5120)/16384+2*inherited4Msource-read/4+120',created_utc=now()));assert forecast<bound-(time.monotonic()-start)
    qz=request(qx,qo);arrays={f'queries_d{d}':v for d,v in qz.items()}
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
        z=request(qx[ix],qo[ix])
        for d in z:assert np.array_equal(z[d],qz[d][ix])
    for d in models:arrays[f'reference_d{d}']=np.empty((REFERENCES,d),np.float32)
    order=np.argsort(ref.rows,kind='stable');load_s=predict_s=0.;digest=hashlib.sha256()
    for begin in range(0,REFERENCES,20000):
        ix=order[begin:begin+20000];tick=time.monotonic();v=ref[ix];load_s+=time.monotonic()-tick;digest.update(ix.tobytes());digest.update(v.tobytes());tick=time.monotonic();z=request(v,ro[ix]);predict_s+=time.monotonic()-tick
        for d in z:arrays[f'reference_d{d}'][ix]=z[d]
        if begin%200000==0:write(out/'projection-live.json',dict(status='running',rows_completed=begin+len(ix),source_read_seconds=load_s,prediction_seconds=predict_s,updated_utc=now()))
    ix=np.array([0,REFERENCES-1,0]);z=request(ref[ix],ro[ix])
    for d in z:assert np.array_equal(z[d],arrays[f'reference_d{d}'][ix])
    sibling=request(qx,qo^1)
    for d in models:arrays[f'queries_d{d}_sibling']=sibling[d]
    path=out/'projection.npz';np.savez_compressed(path,**arrays)
    with np.load(path) as loaded:
        for k,v in arrays.items():assert np.array_equal(loaded[k],v)
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,arrays=bind(path),fits={f'd{d}':bind(out/f'fit-d{d}.json') for d in models},available_dimensions=sorted(models),reference_ids_sha256=truth.array_sha256(np.asarray(ref.ids,np.int64)),query_ids_sha256=truth.array_sha256(np.asarray(qi,np.int64)),source_stream_sha256=digest.hexdigest(),source_pca_verified_rows=source.verified_rows,source_read_seconds=load_s,prediction_seconds=predict_s,canonical_shape=[16,256,768],reverse_singleton_mixed_duplicate_saved_reload_exact=True,
        scope='Original65koverview/query/reference routing inheritedexact. Learned local heads replace localanchorlookup/optimization only. Fullsource-to-coordinate cost measuredseparately; no index-free rootclaim.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='complete' if len(models)==2 else 'partial',registration=bind(REG),projection=bind(out/'projection.json'),completed_utc=now()));source.close()


def dispatch(action,*args):
    from . import chart_projector_evaluate as evaluation
    getattr(evaluation,action)(*args)

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
