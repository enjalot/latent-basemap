"""H23: independent width and optimization-budget interventions in native3D."""
from .common import *
from . import chart_projector as parent,chart_projector_evaluate as evaluation
from .reference_identity_cache import clone
from experiments.universality_capacity_20261028 import sources,profiles
from experiments.benchmark_20261019 import truth
from .window_population_evaluate import pair,feature_names
from .hierarchy_seams import features
import numpy as np
import math,time,sys,io,types

REG=ROOT/'registrations/hierarchy-chart-capacity-work-v1.json'
QUAL=ROOT/'reports/hierarchy-chart-capacity-work-qualification-v1.json'
ADMISSION=ROOT/'audits/hierarchy-chart-capacity-work-admission-v1.json'
ENROLLED=ROOT/'audits/hierarchy-chart-capacity-work-enrollment-v1.json'
EXPERIMENT='UC-B2-H23-chart-capacity-work-v1'
CELLS={'small_long':dict(width=128,updates=16384,seconds=1800,disk=.043),'wide_short':dict(width=256,updates=4096,seconds=1800,disk=.1)}


def directory(ds):return ROOT/'hierarchy'/ds/'chart-capacity-work-v1'
def cell_dir(ds,cell):assert cell in CELLS;return directory(ds)/cell
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    assert r['cells']==CELLS
    return r


def qualify():
    r=registry();torch=parent.configure();rng=np.random.default_rng(301023);records=[];data=torch.as_tensor(rng.normal(size=(16,277,768)).astype(np.float32),device='cuda');labels=torch.as_tensor(rng.normal(size=(16,277,3)).astype(np.float32),device='cuda');batch_owner=torch.arange(16,device='cuda')[:,None]
    for width in (128,256):
        def new():
            model=parent.network(3,width=width);opt=torch.optim.Adam(model.parameters(),lr=.001);gen=torch.Generator(device='cuda').manual_seed(301023);return model,opt,gen
        def steps(model,opt,gen,a,b):
            for step in range(a,b):
                ix=torch.randint(277,(16,256),generator=gen,device='cuda');x=data[batch_owner,ix];y=labels[batch_owner,ix];lr=.00001+.5*(.001-.00001)*(1+math.cos(math.pi*step/8))
                for group in opt.param_groups:group['lr']=lr
                opt.zero_grad(set_to_none=True);loss=(model(x)-y).square().mean((1,2)).sum();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        m,opt,gen=new();steps(m,opt,gen,0,4);buffer=io.BytesIO();torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=gen.get_state()),buffer);digest=hashlib.sha256(buffer.getbuffer()).hexdigest();steps(m,opt,gen,4,8);other,oo,gg=new();buffer.seek(0);saved=torch.load(buffer,map_location='cpu',weights_only=False);other.load_state_dict(saved['model']);oo.load_state_dict(saved['optimizer']);gg.set_state(saved['rng'].cpu());steps(other,oo,gg,4,8)
        for k,v in m.state_dict().items():assert torch.equal(v,other.state_dict()[k])
        for key,state in opt.state_dict()['state'].items():
            for name,value in state.items():assert torch.equal(value,oo.state_dict()['state'][key][name])
        assert torch.equal(gen.get_state(),gg.get_state())
        x=data.cpu().numpy().reshape(-1,768);owner=np.repeat(np.arange(16),277);mean=np.zeros((16,3));scale=np.ones((16,3));z=parent.predict(m,x,owner,mean,scale)
        for ix in (np.arange(len(x)-1,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):assert np.array_equal(z[ix],parent.predict(other,x[ix],owner[ix],mean,scale))
        records.append(dict(width=width,parameters=sum(p.numel() for p in m.parameters()),full_precision_resume_weights_optimizer_rng_exact=True,reverse_singleton_duplicate_reload_exact=True,temporary_checkpoint_sha256=digest,temporary_checkpoint_persisted=False))
    immutable(QUAL,dict(status='passed',registration=bind(REG),records=records,scope='Synthetic actualwidth768input numerical qualification with RAMserializedstate; no scientificreplication ordevelopmentoutcomes.',completed_utc=now()))


def fit(ds,cell):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';config=CELLS[cell];width,horizon=config['width'],config['updates'];out=cell_dir(ds,cell);out.mkdir(parents=True,exist_ok=True);torch=parent.configure();_,_,_,pre,state,source,support,x=parent.source_state(ds);target_binding=r['target_inputs'][ds];target=np.load(checked(read(checked(target_binding))['targets']));owner=target['owner'];y=target['d3'];xx=x[parent.SMALL:];assert np.array_equal(target['training_ids'],support.ids[parent.SMALL:]);groups=[np.flatnonzero(owner==i) for i in range(16)];assert all(len(g)>=256 for g in groups)
    mean=np.stack([y[g].astype(np.float64).mean(0) for g in groups]);scale=np.stack([np.maximum(y[g].astype(np.float64).std(0),1e-6) for g in groups]);baseline=read(checked(r['baseline_fits'][ds]));original_norm=np.load(checked(baseline['normalization']));assert np.array_equal(mean,original_norm['mean']) and np.array_equal(scale,original_norm['scale']);norm=out/'normalization-d3.npz';np.savez_compressed(norm,mean=mean,scale=scale)
    data=[torch.as_tensor(xx[g],device='cuda') for g in groups];labels=[torch.as_tensor(((y[g].astype(np.float64)-mean[i])/scale[i]).astype(np.float32),device='cuda') for i,g in enumerate(groups)];model=parent.network(3,width=width);parameters=sum(p.numel() for p in model.parameters());assert parameters==16*((768*width+width)+(width*width+width)+(width*3+3));initial={k:parent.atlas.sha_bytes(v.detach().cpu().numpy()) for k,v in model.state_dict().items()}
    if width==128:assert initial==baseline['initial_parameter_hashes']
    opt=torch.optim.Adam(model.parameters(),lr=.001);gen=torch.Generator(device='cuda').manual_seed(301021);curve=[];checkpoint=out/'checkpoint-d3.pt';fitstart=time.monotonic()
    def save(step):
        temporary=checkpoint.with_suffix('.tmp');torch.save(dict(step=step,horizon=horizon,width=width,model=model.state_dict(),optimizer=opt.state_dict(),rng=gen.get_state(),registration=bind(REG),targets=target_binding,normalization=bind(norm)),temporary);os.replace(temporary,checkpoint)
    for step in range(horizon):
        ix=[torch.randint(len(g),(256,),generator=gen,device='cuda') for g in groups];batch=torch.stack([v[j] for v,j in zip(data,ix)]);target_batch=torch.stack([v[j] for v,j in zip(labels,ix)]);lr=.00001+.5*(.001-.00001)*(1+math.cos(math.pi*step/horizon))
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True);pred=model(batch);per_owner=(pred-target_batch).square().mean((1,2));loss=per_owner.sum();assert bool(torch.isfinite(loss));loss.backward();gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),5.);assert bool(torch.isfinite(gradient));opt.step()
        if step==63:
            torch.cuda.synchronize();pilot=time.monotonic()-fitstart;save(64);forecast=4*pilot*(horizon-64)/64+90;remaining=config['seconds']-(time.monotonic()-start);immutable(out/'fit-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),first64_update_seconds=pilot,forecast_remaining_seconds=forecast,available_seconds=remaining,formula='4*actualfirst64update mean*remainingupdates+90; pilotupdatescountinhorizon',created_utc=now()));assert forecast<remaining
        if (step+1)%256==0:
            torch.cuda.synchronize();curve.append(dict(update=step+1,normalized_mse_per_owner=per_owner.detach().cpu().tolist(),learning_rate=lr,gradient_norm=float(gradient)));write(out/'fit-live.json',dict(status='running',updates=step+1,horizon=horizon,elapsed_seconds=time.monotonic()-start,last=curve[-1],updated_utc=now()))
        if (step+1)%1024==0:save(step+1)
    z=parent.predict(model,xx,owner,mean,scale);train=np.stack([np.square((z[g].astype(np.float64)-y[g])/scale[i]).mean(0) for i,g in enumerate(groups)]);weights=out/'model-d3.pt';torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},weights);other=parent.network(3,width=width);other.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True));assert np.array_equal(z[:256],parent.predict(other,xx[:256],owner[:256],mean,scale))
    immutable(out/'fit-d3.json',dict(status='complete',registration=bind(REG),dataset=ds,cell=cell,dimension=3,width=width,parameters=parameters,successful_updates=horizon,weights=bind(weights),normalization=bind(norm),targets=target_binding,initial_parameter_hashes=initial,learning_curve=curve,training_normalized_mse_per_owner_axis=train.tolist(),training_rows_per_owner=[len(g) for g in groups],mean_exposures_per_training_row=[horizon*256/len(g) for g in groups],final_reload_exact=True,architecture=f'16 independent768→{width}→{width}→3 exactGELU heads;no learnedsharing.',scope='Same targets/inputs/normalization/Adam/balancedbatches asH21. Horizonchangescosineschedule; equalupdatesnot equalcompute. Widerinitializationuses samefixedrule, notfunction-preservingwidening. No qualityselection.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/'fit-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),fit=bind(out/'fit-d3.json'),optimizer_checkpoint=bind(checkpoint),resume_qualification=bind(QUAL),checkpoint_scope='Finalfullmodel/Adam/RNGretained. Synthetic exactresume qualified; a realinterruptedcontinuation requires separateboundedexecutionidentity.',completed_utc=now()));source.close()


def load_model(path):
    torch=parent.configure();fit=read(path);model=parent.network(3,width=fit.get('width',128));model.load_state_dict(torch.load(checked(fit['weights']),map_location='cpu',weights_only=True));norm=np.load(checked(fit['normalization']));return model,norm['mean'],norm['scale']


def project(ds):
    start=time.monotonic();r=registry();out=directory(ds);models={cell:load_model(cell_dir(ds,cell)/'fit-d3.json') for cell in CELLS if (cell_dir(ds,cell)/'fit-d3.json').exists()}
    if not models:immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No valid fit afterindependentboundedattempts',completed_utc=now()));return
    _,_,inp,pre,state,source,support,x=parent.source_state(ds);role=np.load(checked(pre['roles']));q,pos,_=parent.atlas.query_pack(ds,parent.atlas.registry());qx=q['vectors'][pos];qi=q['ids'][pos];rp=np.load(checked(read(checked(inp['root_projection']))['arrays']));qo,ro=rp['query_owner'],rp['reference_owner'][:parent.REFERENCES];ref=source.role('reference_clean',parent.REFERENCES);assert np.array_equal(ref.ids,role['reference_ids'][:parent.REFERENCES]) and np.array_equal(qi,role['query_ids'])
    def request(v,owners):return {c:parent.predict(m,v,owners,mean,scale) for c,(m,mean,scale) in models.items()}
    bulk=np.tile(np.arange(4096,5120),16);times=[]
    for repeat in range(2):
        tick=time.monotonic();z=request(qx[bulk],qo[bulk]);times.append(time.monotonic()-tick)
        if repeat:
            for c in z:assert np.array_equal(z[c],previous[c])
        previous=z
    old_io=read(checked(inp['root_projection']))['source_read_seconds'];forecast=4*times[-1]*(parent.REFERENCES+len(qi))/len(bulk)+2*old_io/4+120;remaining=900-(time.monotonic()-start);immutable(out/'projection-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),cold_warm_seconds=times,inherited4m_source_seconds=old_io,forecast_remaining_seconds=forecast,available_seconds=remaining,formula='4*warm16384allavailablemodels*(1M+5120)/16384+2*old4MsourceIO/4+120',created_utc=now()));assert forecast<remaining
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
    immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='complete' if len(models)==2 else 'partial',registration=bind(REG),projections=records,source_read_seconds=load_s,prediction_seconds=predict_s,elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def evaluate(action,ds,cell):
    assert action in ('score','movement');r=registry();out=cell_dir(ds,cell);out.mkdir(parents=True,exist_ok=True)
    if not (out/'projection.json').exists():immutable(out/(action+'-attempt.json'),dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No valid cellprojection',completed_utc=now()));return
    adapter=types.SimpleNamespace(registry=registry,directory=lambda ds:cell_dir(ds,cell),REG=REG,REFERENCES=parent.REFERENCES,atlas=parent.atlas,base=parent.base,geometry=parent.geometry,ROOT_SUPPORT=parent.ROOT_SUPPORT)
    def record(path,value):
        if Path(path).name=='movement.json' and 'metric_order' in value:
            assert all(k.startswith('d3_') for k in value['metric_order']);value=dict(value,scientific_status='complete',declared_dimension_scope='Native3D only; both originalH21dimensions are not a requirement ofH23.')
        immutable(path,value)
    meta=clone(evaluation.metadata,study=adapter);function=clone(getattr(evaluation,action),study=adapter,metadata=meta,immutable=record)
    if action=='score':function(ds,3)
    else:function(ds)
    result=out/('d3-profile.json' if action=='score' else 'movement.json');immutable(out/(action+'-attempt.json'),dict(status='complete',scientific_status='complete',registration=bind(REG),result=bind(result),scope='Same originalH21 numerical evaluation bytecode inprivate namespace; onlycelloutputnamespace/registration supplied.',completed_utc=now()))


def compare(ds):
    r=registry();out=directory(ds);paths=dict(teacher=checked(r['inputs'][ds]['baseline_profiles']['d3']),small_short=checked(r['baseline_profiles'][ds]));paths.update({c:cell_dir(ds,c)/'d3-profile.json' for c in CELLS});data={k:dict(np.load(checked(read(p)['per_query']))) for k,p in paths.items() if p.exists()};bindings={k:bind(paths[k]) for k in data};specs=[('width_at_short_budget',{'small_short':-1,'wide_short':1}),('budget_at_small_width',{'small_short':-1,'small_long':1}),('wide_short_minus_small_long',{'small_long':-1,'wide_short':1})]+[(c+'_minus_teacher',{'teacher':-1,c:1}) for c in CELLS];comparisons=[];missing=[]
    for name,coefs in specs:
        absent=[k for k in coefs if k not in data]
        if absent:missing.append(dict(name=name,missing_models=absent));continue
        first=data[next(iter(coefs))]
        for k in coefs:pair(first,data[k]);assert np.array_equal(first['eligible_reference_count'],data[k]['eligible_reference_count'])
        delta=sum(c*features(data[k]) for k,c in coefs.items());families=first['query_families'];cohorts=dict(all=np.arange(len(families)),original_source_boundary=np.flatnonzero(first['boundary']),original_source_interior=np.flatnonzero(~first['boundary']),overview_boundary=np.flatnonzero(first['overview_boundary']),overview_interior=np.flatnonzero(~first['overview_boundary']));cohorts.update({f'overview_window_{i}':np.flatnonzero(first['query_owner']==i) for i in range(16)});gs={k:profiles.mean_intervals(delta[ix],families[ix]) for k,ix in cohorts.items() if len(ix)>=30};ci=np.asarray(gs['all']['ci95_percentile'])
        gate=dict(B15_noninferiority=bool(ci[0,0]>=-.005),B250_noninferiority=bool(ci[1,0]>=-.005),B2000_noninferiority=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01)) if name.endswith('_minus_teacher') else (None if name=='wide_short_minus_small_long' else dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01)))
        comparisons.append(dict(name=name,coefficients=coefs,inputs={k:bindings[k] for k in coefs},groups=gs,registered_utility=gate))
    fidelities=[]
    for c,v in data.items():
        if c=='teacher':continue
        pair(data['teacher'],v);fidelity=np.array([len(set(a)&set(b))/15 for a,b in zip(data['teacher']['map_top15_reference_positions'],v['map_top15_reference_positions'])]);p=out/(c+'-teacher-neighbor-fidelity.npz');np.savez_compressed(p,query_ids=v['query_ids'],families=v['query_families'],retained_fraction=fidelity);fidelities.append(dict(cell=c,per_query=bind(p),mean_interval=profiles.mean_intervals(fidelity[:,None],v['query_families'])))
    immutable(out/'contrasts.json',dict(status='complete',scientific_status='partial' if missing else 'complete',registration=bind(REG),dataset=ds,comparisons=comparisons,unavailable=missing,teacher_neighbor_fidelity=fidelities,feature_names=feature_names(next(iter(data.values()))),scope='Native3Donly. Width andbudget interventions comparedtoexactoldsmall-shortbaseline; wide-longcellnotpresent, so no interaction identified. Cosinehorizonchangeswithbudget; equalupdatesnot equalcompute. Conditionalfixedfit/developmentintervals, no confirmation/promotion.',completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
