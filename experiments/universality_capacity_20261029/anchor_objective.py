"""Fixed-chart arrival objectives, independent of window/geometry selection."""
from .common import *
from . import hierarchy_atlas as atlas, hierarchy_overview_charts as overview, hierarchy_math as geometry
from . import anchor_objective_kernel as kernel
from .jobs import spec, enqueue
from experiments.universality_capacity_20261028 import profiles
import numpy as np
import sys, time

REG=ROOT/'registrations/hierarchy-anchor-objective-v1.json'
QUAL=ROOT/'reports/hierarchy-anchor-objective-qualification-v1.json'
EXPERIMENT='UC-B2-H7-anchor-objective-v1'
PARTITIONS=('source','overview')
MODELS=('attraction','repulsion')
POPULATIONS=('65536','262144','262144-fixed65536')
STATS=['initial_loss','final_fp64_loss','stored_fp32_loss','accepted_steps','backtracks','final_gradient_norm','displacement','stop_code','stored_loss_change']


def parent(ds,partition):
    assert partition in PARTITIONS
    return atlas.directory(ds) if partition=='source' else overview.directory(ds)


def directory(ds,partition):return ROOT/'hierarchy'/ds/('anchor-objective-'+partition+'-v1')


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def score_seconds(pop):return 600 if pop=='65536' else 2400


def statistics(stats):
    return dict(rows=len(stats),columns=STATS,means=stats.mean(0).tolist(),
        quantiles=np.quantile(stats,[0,.1,.5,.9,.95,.99,1],axis=0).T.tolist(),
        stop_counts={str(code):int((stats[:,7]==code).sum()) for code in (0,1,2)},
        stop_meanings={'0':'iteration_bound','1':'gradient_tolerance','2':'no_accepted_descent'})


def qualify():
    r=registry();a,b=r['kernel']['a'],r['kernel']['b'];rng=np.random.default_rng(271030)
    maximum=0.
    for strength in (0.,5.):
        for near in (False,True):
            positive=rng.normal(size=(15,2));negative=rng.normal(size=(128,2));weights=rng.random(15);weights/=weights.sum()
            y=positive[0]+(1e-5 if near else .3)
            if near:negative[0]=y
            loss,grad=kernel.loss_gradient(y,positive,weights,negative,a,b,strength)
            def independent(z):
                t=np.square(z-positive).sum(1)+1e-4;u=a*t**b
                tn=np.square(z-negative).sum(1)+1e-4;un=a*tn**b
                return float((weights*np.log1p(u)).sum()+strength*np.log1p(1/un).mean())
            assert abs(loss-independent(y))<1e-10
            witness=np.array([(independent(y+np.eye(2)[i]*1e-6)-independent(y-np.eye(2)[i]*1e-6))/2e-6 for i in range(2)])
            error=float(np.max(np.abs(witness-grad)));maximum=max(maximum,error)
            assert np.allclose(witness,grad,atol=2e-5,rtol=1e-5)
    layout=rng.normal(size=(1024,2)).astype(np.float32);owner=np.arange(48)%4
    candidates=np.stack([np.arange(i*256,i*256+143) for i in range(4)])
    neighbors=np.stack([rng.choice(np.arange(i*256,(i+1)*256),15,replace=False) for i in owner])
    distances=np.sort(rng.random((48,15)),axis=1).astype(np.float32);before=atlas.sha_bytes(layout)
    for i in range(48):assert not np.isin(kernel.negative_rows(candidates[owner[i]],neighbors[i]),neighbors[i]).any()
    for strength in (0.,5.):
        z,s=kernel.place(layout,neighbors,distances,owner,candidates,a,b,strength)
        zr,sr=kernel.place(layout,neighbors[::-1].copy(),distances[::-1].copy(),owner[::-1].copy(),candidates,a,b,strength)
        assert np.array_equal(z,zr[::-1]) and np.array_equal(s,sr[::-1])
        one,_=kernel.place(layout,neighbors[:1],distances[:1],owner[:1],candidates,a,b,strength);assert np.array_equal(one,z[:1])
        ix=np.r_[24:48,0:24,0];mixed,_=kernel.place(layout.copy(),neighbors[ix],distances[ix],owner[ix],candidates.copy(),a,b,strength)
        assert np.array_equal(mixed,z[ix])
    assert before==atlas.sha_bytes(layout)
    immutable(QUAL,dict(status='passed',registration=bind(REG),analytic_independent_gradient_max_abs_error=maximum,
        objective_descent_and_fp32_allowance=True,negative_pool_excludes_positive_ids=True,reverse_singleton_mixed_duplicate_reload_exact=True,
        training_coordinates_unchanged=True,scope='Numerical fixtures only; not scientific replication or development outcomes.',completed_utc=now()))


def prepare(ds,partition):
    r=registry();assert read(QUAL)['status']=='passed';out=directory(ds,partition);out.mkdir(parents=True,exist_ok=True)
    inputs=r['inputs'][ds][partition];pre=read(checked(inputs['prepare']));router=np.load(checked(pre['router']))
    ids=router['training_ids'];owner=router['training_owner'];layout=np.load(checked(read(checked(inputs['local_fit']))['coordinates']))
    candidates=[];rms=[]
    for label in range(16):
        ix=np.flatnonzero(owner==label);ix=ix[np.argsort(ids[ix],kind='stable')];assert len(ix)>=143
        candidates.append(np.random.default_rng(271030+label).permutation(ix)[:143])
        z=layout[ix].astype(np.float64);rms.append(float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())))
    assert min(rms)>0
    path=out/'serving-state.npz';np.savez_compressed(path,negative_candidates=np.asarray(candidates),chart_rms=np.asarray(rms))
    immutable(out/'prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,partition=partition,
        inherited=inputs,serving_state=bind(path),training_coordinates_sha256=atlas.sha_bytes(layout),
        negative_policy='First128 nonpositive IDs from a fixed143-position training-only candidate order per chart; no arrival-ID, batch or other-query dependence.',completed_utc=now()))


def project(ds,partition):
    start=time.monotonic();r=registry();out=directory(ds,partition);pre=read(out/'prepare.json');inp=pre['inherited']
    old=np.load(checked(read(checked(inp['projection']))['arrays']));state=np.load(checked(pre['serving_state']))
    layout=np.load(checked(read(checked(inp['local_fit']))['coordinates']));a,b=r['kernel']['a'],r['kernel']['b'];candidates=state['negative_candidates']
    before=atlas.sha_bytes(layout);timings={};pilot=np.arange(4096,5120)
    def place(role,ix,strength):
        key='query_owner' if role=='queries' else 'reference_owner'
        return kernel.place(layout,old[role+'_local_neighbors'][ix],old[role+'_local_distances'][ix],old[key][ix],candidates,a,b,strength)
    for model,strength in (('attraction',0.),('repulsion',5.)):
        obs=[]
        for repeat in range(2):
            tick=time.monotonic();z,s=place('queries',pilot,strength);obs.append(time.monotonic()-tick)
            if repeat:assert np.array_equal(z,previous[0]) and np.array_equal(s,previous[1])
            previous=(z,s)
        timings[model]=dict(cold_seconds=obs[0],warm_seconds=obs[1])
    forecast=4*sum(v['warm_seconds'] for v in timings.values())*(262144+5120)/1024+240
    immutable(out/'projection-cost-admission.json',dict(status='admitted' if forecast<1800-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),calibration_queries=1024,timings=timings,forecast_remaining_seconds=forecast,stage_seconds=1800,created_utc=now()))
    assert forecast<1800-(time.monotonic()-start)
    arrays={k:old[k] for k in ('query_ids','query_families','reference_ids','query_owner','reference_owner','query_boundary_margin')}
    if partition=='overview':arrays['overview_query_boundary_margin']=old['overview_query_boundary_margin']
    statistics_by_role={}
    for role in ('queries','reference'):
        count=len(old[role+'_local_neighbors']);ix=np.arange(count)
        barycentric=geometry.interpolation(layout,old[role+'_local_neighbors'],old[role+'_local_distances'])
        assert np.array_equal(barycentric,old[role+'_local'])
        for model,strength in (('attraction',0.),('repulsion',5.)):
            tick=time.monotonic();z,s=place(role,ix,strength);elapsed=time.monotonic()-tick
            arrays[role+'_'+model]=z;statistics_by_role[role+'_'+model]=dict(**statistics(s),seconds=elapsed)
            if role=='queries':
                arrays['optimizer_'+model]=s
                reverse,_=place(role,np.arange(31,-1,-1),strength);assert np.array_equal(reverse[::-1],z[:32])
                single,_=place(role,np.array([0]),strength);assert np.array_equal(single,z[:1])
                mixed,_=place(role,np.r_[32:64,0:32],strength);assert np.array_equal(mixed[32:],z[:32])
    assert before==atlas.sha_bytes(layout)
    path=out/'projection.npz';np.savez_compressed(path,**arrays)
    loaded=np.load(path)
    for key,value in arrays.items():assert np.array_equal(loaded[key],value)
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,partition=partition,
        arrays=bind(path),inherited_projection=inp['projection'],preparation=bind(out/'prepare.json'),
        optimizer_statistics=statistics_by_role,baseline_interpolation_exact=True,reverse_singleton_mixed_reload_exact=True,
        training_coordinates_unchanged=True,timing_scope='Coordinate optimization with precomputed fixed source neighbors; complete serving separately measured.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def dispatch(action,*args):
    from . import anchor_objective_evaluate
    getattr(anchor_objective_evaluate,action)(*args)


def register():
    from . import anchor_objective_evaluate as evaluation,anchor_objective_performance as performance
    from .scheduler_v3 import admission_lock,charged_cpu_seconds
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import umap.umap_ as native
    a,b=native.find_ab_params(1,.1);inputs={}
    for ds in ('openalex','monet'):
        inputs[ds]={}
        for partition in PARTITIONS:
            out=parent(ds,partition)
            inputs[ds][partition]={name:bind(out/file) for name,file in [('prepare','prepare.json'),('projection','projection.json'),('local_fit','local-fit.json'),('global_fit','global-fit.json'),('baseline','262144-local_window.json')]}
    sources=list(dict.fromkeys([str(__file__),str(kernel.__file__),str(evaluation.__file__),str(performance.__file__),str(native.__file__),
        *[v['path'] for v in read(overview.REG)['sources']]]))
    work=[(1,300,2,False),(4,90,2,False),(4,1800,2,False),(8,600,2,False),(16,2400,2,False),
        (12,180,2,False),(4,180,2,False),(4,180,2,False),(4,600,4,True)]
    newcpu=sum(n*(s+20)*(t+1) for n,s,t,g in work);newgpu=sum(n*(s+20) for n,s,t,g in work if g)
    terminal=set();cpu=gpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        j=read(p.parent/'spec.json');v=read(p);terminal.add(j['id']);cpu+=charged_cpu_seconds(v,p.parent);gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'accounting').glob('*.json'):
        v=read(p)
        if 'cpu_seconds' in v:cpu+=v['cpu_seconds'];gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if j['id'] not in terminal:cpu+=(j['seconds']+20)*(j['threads']+1);gpu+=j['seconds']+20 if j['gpu'] else 0
    assert (cpu+newcpu)/3600<232 and (gpu+newgpu)/3600<24
    with admission_lock(ROOT):
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            parent_registrations=[bind(atlas.REG),bind(overview.REG)],sources=[bind(p) for p in sources],inputs=inputs,phase='larger_followup',
            question='Can independent placement against fixed chart anchors improve unseen detail without changing the chart or window?',
            hypothesis='Weighted averaging may not place arrivals well in native chart geometry. Attraction-only optimization separates the coordinate objective from explicit negative-anchor repulsion. Effects can depend on chart/window coherence.',
            design='Both datasets, source-tree and overview-tree16 windows, existing65536-point native2D local charts. Reuse original barycentric quality baseline. Same exact source15 anchors and exponential normalized affinity weights in all arms. Attraction-only and attraction+repulsion are independent additions. No refitting,3D sweep or seed/draw replication.',
            objective='Positive sum w*log1p(a*t^b), negative strength*mean(log1p(1/(a*t^b))), t=squared map distance+1e-4; strength0 or5. Fixed128 nonpositive training anchors per point from a143-item per-chart training roster. Explicit proxy objective, not an implementation of native UMAP transform or its stochastic optimizer.',
            kernel=dict(a=float(a),b=float(b),origin='Pinned native find_ab_params(spread=1,min_dist=.1)',distance_epsilon=1e-4),
            optimizer='Original FP32 barycenter initialization; FP64 per-point arithmetic,32iterations,component gradient clamp4,initial step.25,max8 halvings,Armijo1e-4; gradient tolerance1e-10. FinalFP32 objective may increase by at most1e-6 relative to initial. No query-ID randomness or arrival interaction. Iteration-bound/no-descent stops are reported, not hidden as convergence.',
            negative_roster='Sort training IDs within each existing chart, then seed271030+chart permutation. Store first143 rows. For each point exclude15 positives and take first128. No new source targets or evaluation-derived negatives. Finite negative roster is a potential limitation, not an isolated causal factor here.',
            roles='Same4096 exposed development queries,1024 calibration arrivals;65536/262144 clean references and fixed65536 targets under262144 competition. Confirmation and sealed reserve remain closed.',
            evaluation='Six budgets, zeros, inverse-budget tails, coverage/excluded/missed mass, source excess, source cohorts and density; optimizer loss/stop/displacement distributions; chart-normalized version movement. Existing training coordinates and subsequent-arrival persistence remain distinct. Local frames never concatenated for unrestricted ranking.',
            performance='Four fresh600second GPU workers measure each full existing-embedding to overview+local coordinate pipeline on fixed1024calibration arrivals. Batch1/32/256/1024 with3warm observations each. Include canonical source/PCA, support/index load, exact source search, routing and optimization; exclude encoder, map-neighbor ranking,network/render. Shared-host observations, no p95/OS-cold-cache claim.',
            gates=dict(useful_B15_lower=.005,B2000_lower_guard=-.005,zero_B15_upper_guard=.01,interpretation='Exploratory margins only; full tradeoffs retained, no promotion/family rejection.'),
            forecast=dict(new_cpu_core_hours_bound=newcpu/3600,new_gpu_stage_hours_bound=newgpu/3600,new_disk_gib_bound=.15,
                campaign_cpu_core_hours_full_bound=(cpu+newcpu)/3600,campaign_gpu_stage_hours_full_bound=(gpu+newgpu)/3600),
            stopping='One fixed optimizer recipe. Independent qualification before outcomes. Project1800s with4xsum warm1024-time extrapolation+240 gate; score600/2400s with4xpilot+60. No parameter sweeps, dynamic refitting or automatic retries. Cost-limited cells remain unresolved; all36hour/global limits apply.'))
        def add(ds,partition,action,args,seconds,disk,outputs,deps=(),gpu=False,threads=2):
            name='30-anchor-'+action+'-'+ds+'-'+partition+('-'+'-'.join(map(str,args)) if args else '')
            argv=[action,*([ds,partition] if ds!='shared' else []),*args] if action in ('qualify','prepare','project') else ['dispatch',action,ds,partition,*args]
            module=MODULE+'.anchor_objective'
            if action=='performance':module=MODULE+'.anchor_objective_performance';argv=['run',ds,partition]
            j=spec(name,module,argv,threads=threads,memory=8,seconds=seconds,disk=disk,gpu=gpu,
                outputs=outputs,card='U7',experiment=EXPERIMENT,registration=REG,sources=sources)
            j['research_phase']='larger_followup';j['priority']=35
            if gpu:j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
            enqueue(j,deps)
        add('shared','shared','qualify',[],300,.005,[QUAL])
        for ds in inputs:
            for partition in PARTITIONS:
                out=directory(ds,partition)
                add(ds,partition,'prepare',[],90,.002,[out/'prepare.json'],[dict(path=str(QUAL),status='passed')])
                add(ds,partition,'project',[],1800,.015,[out/'projection.json'],[dict(path=str(out/'prepare.json'),status='complete')])
                for pop in POPULATIONS:
                    for model in MODELS:add(ds,partition,'score',[pop,model],score_seconds(pop),.003,[out/(pop+'-'+model+'.json')],[dict(path=str(out/'projection.json'),status='complete')])
                    add(ds,partition,'compare',[pop],180,.003,[out/(pop+'-contrasts.json')],[dict(path=str(out/(pop+'-'+model+'.json')),status='complete') for model in MODELS])
                add(ds,partition,'density',[],180,.003,[out/'density-contrasts.json'],[dict(path=str(out/(pop+'-'+model+'.json')),status='complete') for pop in POPULATIONS for model in MODELS])
                add(ds,partition,'movement',[],180,.003,[out/'movement.json'],[dict(path=str(out/'projection.json'),status='complete')])
                add(ds,partition,'performance',[],600,.003,[out/'performance.json'],[dict(path=str(out/'projection.json'),status='complete')],gpu=True,threads=4)
    print(json.dumps(read(REG)['forecast'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
