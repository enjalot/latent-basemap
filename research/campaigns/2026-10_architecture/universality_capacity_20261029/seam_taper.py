"""Fixed shared-frame residual taper and explicit source-interpolation paths."""
from .common import *
from . import hierarchy_overview_charts as parent,hierarchy_math as geometry,hierarchy_windows_v2 as spatial
from .jobs import spec,enqueue
from experiments.universality_capacity_20261028 import profiles
import numpy as np
import sys,time

REG=ROOT/'registrations/hierarchy-seam-taper-v1.json'
QUAL=ROOT/'reports/hierarchy-seam-taper-qualification-v1.json'
EXPERIMENT='UC-B2-H8-seam-taper-v1'
POPULATIONS=('65536','262144','262144-fixed65536')
MODELS=('aligned_window','tapered_window','aligned_all','tapered_all')
BANDWIDTH=.1


def directory(ds):return ROOT/'hierarchy'/ds/'seam-taper-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    checked(r['parent']);return r


def taper(root,local,tree):
    root=np.asarray(root,np.float32);local=np.asarray(local,np.float32)
    margin,last=parent.margin(root,tree,tree['split_deviation'])
    alpha=np.clip(margin/BANDWIDTH,0,1)
    z=((1-alpha[:,None])*root.astype(np.float64)+alpha[:,None]*local.astype(np.float64)).astype(np.float32)
    return z,alpha,margin,last


def score_seconds(pop,model):
    if model.endswith('_window'):return 600 if pop=='65536' else 2400
    return 300 if pop=='65536' else 600


def qualify():
    registry();rng=np.random.default_rng(30100445);x=rng.normal(size=(2048,2)).astype(np.float32)
    tree=spatial.make_tree(x,4);dev=np.zeros(32)
    for depth in range(4):
        nodes=spatial.route(x,tree,depth)
        for n in np.unique(nodes):dev[n]=np.std(x[nodes==n,tree['axes'][n]].astype(np.float64))
    tree['split_deviation']=dev
    local=x*2+np.array([3,-2],np.float32);z,a,m,last=taper(x,local,tree)
    assert np.array_equal(z[::-1],taper(x[::-1],local[::-1],tree)[0])
    assert np.array_equal(z[:1],taper(x[:1],local[:1],tree)[0])
    assert np.array_equal(z[:17],taper(np.r_[x[:17],x[80:90]],np.r_[local[:17],local[80:90]],tree)[0][:17])
    assert np.array_equal(z[a==1],local[a==1])
    # A point on the root cut has zero residual regardless of chart frame.
    boundary=np.zeros((1,2),np.float64);boundary[0,tree['axes'][1]]=tree['cuts'][1]
    # Use an exactly representable synthetic cut to test the endpoint rule.
    t={k:v.copy() for k,v in tree.items()};t['cuts'][1]=0.;boundary[0,tree['axes'][1]]=0.
    actual,aa,_,_=taper(boundary,np.array([[100.,-200.]]),t)
    assert aa[0]==0 and np.array_equal(actual,boundary.astype(np.float32))
    radius=np.linalg.norm(z.astype(np.float64)-x,axis=1)
    assert np.allclose(radius,a*np.linalg.norm(local.astype(np.float64)-x,axis=1),rtol=2e-6,atol=1e-6)
    immutable(QUAL,dict(status='passed',registration=bind(REG),root_at_boundary=True,local_interior_exact=True,
        reverse_singleton_mixed_exact=True,construction_identity_verified=True,
        scope='Numerical taper qualification. Shrinking residual by construction does not establish retrieval quality, perceptual smoothness or continuity of source-anchor lookup.',completed_utc=now()))


def prepare(ds):
    r=registry();assert read(QUAL)['status']=='passed';out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    p=read(checked(r['inputs'][ds]['preparation']));tree=dict(np.load(checked(p['router'])))
    root=np.load(checked(read(checked(r['inputs'][ds]['global_fit']))['coordinates']))
    ids=tree['training_ids'];families=tree['training_families'];owner=tree['training_owner']
    assert np.array_equal(spatial.route(root,tree,4)-16,owner)
    pairs=[]
    for node in range(8,16):
        left=np.flatnonzero(owner==2*node-16);right=np.flatnonzero(owner==2*node+1-16)
        axis=tree['axes'][node];cut=tree['cuts'][node]
        left=left[np.lexsort((ids[left],np.abs(root[left,axis]-cut)))[:8]]
        right=right[np.lexsort((ids[right],np.abs(root[right,axis]-cut)))[:64]]
        available=set(map(int,right))
        for a in left:
            choices=np.array(sorted(available),np.int64)
            dist=np.square(root[choices].astype(np.float64)-root[a]).sum(1)
            b=int(choices[np.lexsort((ids[choices],dist))[0]]);available.remove(b);pairs.append((int(a),b))
    pairs=np.asarray(pairs,np.int64);assert pairs.shape==(64,2) and len(np.unique(pairs))==128
    # Paths sharing an endpoint family belong to one bootstrap cluster.
    cluster=np.arange(64);seen={}
    def find(i):
        while cluster[i]!=i:cluster[i]=cluster[cluster[i]];i=int(cluster[i])
        return i
    for i,ff in enumerate(families[pairs]):
        for f in ff:
            if int(f) in seen:cluster[find(i)]=find(seen[int(f)])
            else:seen[int(f)]=i
    clusters=np.array([find(i) for i in range(64)],np.int64)
    np.savez_compressed(out/'paths.npz',training_positions=pairs,endpoint_ids=ids[pairs],endpoint_families=families[pairs],path_clusters=clusters,
        lambdas=np.linspace(0,1,65,dtype=np.float64))
    immutable(out/'prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,parent_preparation=r['inputs'][ds]['preparation'],
        paths=bind(out/'paths.npz'),paths_count=64,points_per_path=65,
        selection='Training-only:8 left endpoints nearest each last-level split; unique matched right endpoints nearest in the frozen overview among64 near-split candidates. Stable-ID ties. No seam/quality outcome used.',
        path_scope='Normalized straight interpolation of existing training embeddings, a synthetic path diagnostic. Endpoints are inserted as fresh vectors rather than forced to their fitted coordinates. Paths are not newly collected data or a perceptual browsing benchmark.',completed_utc=now()))


def project(ds):
    start=time.monotonic();r=registry();out=directory(ds);pre=read(checked(r['inputs'][ds]['preparation']))
    tree=dict(np.load(checked(pre['router'])));p=read(checked(r['inputs'][ds]['projection']));old=np.load(checked(p['arrays']))
    arrays={k:old[k] for k in ('query_ids','query_positions','query_families','reference_ids','query_owner','reference_owner','query_boundary_margin')}
    timings={}
    for name in ('queries','reference'):
        root=old[name+'_global'];local=old[name+'_local_aligned'];tick=time.monotonic();z,a,margin,last=taper(root,local,tree)
        timings[name]=time.monotonic()-tick
        arrays[name+'_root']=root;arrays[name+'_aligned']=local;arrays[name+'_tapered']=z;arrays[name+'_alpha']=a
        if name=='queries':
            assert np.array_equal(z,taper(root[::-1],local[::-1],tree)[0][::-1])
            assert np.array_equal(z[:1],taper(root[:1],local[:1],tree)[0])
            arrays['overview_margin']=margin;arrays['overview_last_margin']=last
            assert np.array_equal(margin,old['overview_query_boundary_margin'])
    path=out/'projection.npz';np.savez_compressed(path,**arrays)
    reload=np.load(path);assert np.array_equal(reload['queries_tapered'],arrays['queries_tapered'])
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,parent_projection=r['inputs'][ds]['projection'],
        arrays=bind(path),truths=p['truths'],postplacement_seconds=timings,independent_arrival_checks=True,reload_exact=True,
        persistence='Frozen overview, router, local charts, training-only frame transforms and taper. Each point has one owned coordinate in the shared root frame, independent of other arrivals.',
        cost_scope='Postplacement overhead only; complete serving also requires inherited preprocessing and both root/local source-anchor searches. No p95 or complete latency claim from this timing.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def trajectory(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease();start=time.monotonic();r=registry();out=directory(ds)
    plan=np.load(checked(read(out/'prepare.json')['paths']));pairs=plan['training_positions'];lam=plan['lambdas']
    source,role,x=parent.atlas.support(ds);pre=read(checked(r['inputs'][ds]['preparation']));tree=dict(np.load(checked(pre['router'])))
    root=np.load(checked(read(checked(r['inputs'][ds]['global_fit']))['coordinates']))
    local=np.load(checked(read(checked(r['inputs'][ds]['local_fit']))['coordinates']))
    owner=tree['training_owner'];aligned,transforms=geometry.align_charts(local,root,owner)
    before=[parent.atlas.sha_bytes(v) for v in (root,local)]
    raw=(1-lam[None,:,None])*x[pairs[:,0],None,:].astype(np.float64)+lam[None,:,None]*x[pairs[:,1],None,:].astype(np.float64)
    norms=np.linalg.norm(raw,axis=2,keepdims=True);assert np.all(norms>1e-10)
    raw/=norms;query=raw.reshape(-1,768).astype(np.float32)
    ids=-1-np.arange(len(query),dtype=np.int64)
    tick=time.monotonic();nn,dd=geometry.nearest(query,x,ids,role.ids);global_z=geometry.interpolation(root,nn,dd)
    routing=spatial.route(global_z,tree,4)-16
    ln,ld=parent.atlas.local_search(x,query,role.ids,ids,owner,routing);local_z=geometry.interpolation(aligned,ln,ld)
    search_seconds=time.monotonic()-tick;tapered,alpha,margin,last=taper(global_z,local_z,tree)
    # Reverse source lookup and the whole final map on a fixed first32 path points.
    rn,rd=geometry.nearest(query[:32][::-1].copy(),x,ids[:32][::-1].copy(),role.ids)
    rz=geometry.interpolation(root,rn,rd);ro=spatial.route(rz,tree,4)-16
    rn,rd=parent.atlas.local_search(x,query[:32][::-1].copy(),role.ids,ids[:32][::-1].copy(),owner,ro)
    reverse=taper(rz,geometry.interpolation(aligned,rn,rd),tree)[0][::-1]
    assert np.array_equal(reverse,tapered[:32])
    assert before==[parent.atlas.sha_bytes(v) for v in (root,local)]
    rms=float(np.sqrt(np.square(root.astype(np.float64)-root.mean(0,dtype=np.float64)).sum(1).mean()))
    coords=np.stack((global_z,local_z,tapered)).reshape(3,64,65,2)
    jumps=np.linalg.norm(np.diff(coords.astype(np.float64),axis=2),axis=3)/rms
    crossed=np.diff(routing.reshape(64,65),axis=1)!=0
    # All-path maxima remain primary; no dropping paths that did not cross.
    maxima=jumps.max(2).T;delta=maxima[:,2:3]-maxima[:,1:2]
    output=out/'trajectory.npz';np.savez_compressed(output,coordinates=coords,owners=routing.reshape(64,65),alpha=alpha.reshape(64,65),
        jumps=jumps,crossed=crossed,endpoint_ids=plan['endpoint_ids'],path_clusters=plan['path_clusters'],lambdas=lam)
    crossing={}
    for name,mask in [('crossing_steps',crossed),('within_window_steps',~crossed)]:
        crossing[name]=dict(steps=int(mask.sum()),jump_quantiles=np.quantile(jumps[:,mask],[.1,.5,.9,.95,.99],axis=1).T.tolist() if mask.any() else None)
    immutable(out/'trajectory.json',dict(status='complete',registration=bind(REG),dataset=ds,paths=bind(out/'prepare.json'),per_path=bind(output),
        coordinate_order=['root','aligned_owned','tapered_owned'],root_rms=rms,paths_crossing_any=int(crossed.any(1).sum()),paths_total=64,
        max_step_jump=profiles.mean_intervals(maxima,plan['path_clusters']),taper_minus_aligned_max_jump=profiles.mean_intervals(delta,plan['path_clusters']),
        max_jump_quantiles=np.quantile(maxima,[.1,.5,.9,.95,.99],axis=0).T.tolist(),crossing=crossing,
        reverse_pipeline_exact=True,frozen_training_geometry=True,lookup_and_placement_seconds=search_seconds,
        scope='Fixed synthetic training-endpoint paths;65 samples do not establish a mathematical supremum or perceptual tolerance. Root anchor lookup can itself jump. Intervals cluster paths sharing endpoint families and condition on this roster.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


def dispatch(action,*args):
    from . import seam_taper_evaluate
    getattr(seam_taper_evaluate,action)(*args)


def register():
    from . import seam_taper_evaluate as evaluation
    from .scheduler_v3 import admission_lock,charged_cpu_seconds
    pr=parent.registry();inputs={}
    for ds in ('openalex','monet'):
        out=parent.directory(ds)
        inputs[ds]={name:bind(out/file) for name,file in [('preparation','prepare.json'),('projection','projection.json'),('global_fit','global-fit.json'),('local_fit','local-fit.json'),('movement','movement.json'),('primary','262144-partition-contrasts.json')]}
        assert read(out/'262144-fixed65536-partition-contrasts.json')['status']=='complete'
    sources=list(dict.fromkeys([str(__file__),str(evaluation.__file__),*[b['path'] for b in pr['sources']]]))
    work=[(1,180,2,False),(2,90,2,False),(2,180,2,False),(4,600,2,False),(8,2400,2,False),(4,300,2,False),
          (8,600,2,False),(6,300,2,False),(2,180,2,False),(2,180,2,False),(2,900,4,True)]
    newcpu=sum(n*(sec+20)*(th+1) for n,sec,th,g in work);newgpu=sum(n*(sec+20) for n,sec,th,g in work if g)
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
            phase='larger_followup',parent=bind(parent.REG),sources=[bind(p) for p in sources],inputs=inputs,
            question='Can a fixed shared-frame taper reduce window-transition jumps while preserving useful unseen-point detail?',
            hypothesis='Independent aligned charts disagree near boundaries. Suppressing their residual there may reduce jumps, but can erase local detail or create crowding. Better same-point agreement alone is not utility.',
            recipe='Keep the H5 overview/tree/localcharts/training-only similarity transforms. alpha=clip(minimum absolute ancestor split margin divided by its training SD /0.1,0,1). Coordinate=(1-alpha)*overview+alpha*aligned_local, FP64 rowwise thenFP32. Same0.1 boundary width as earlier fixed cohort rule; no tuning. Old aligned owned coordinates are the control.',
            contracts='Evaluate both each-point-owned-window candidates and all candidates in the explicit common root frame. Whole-source truth mass stays fixed; candidate filtering and geometry remain separate. Every point owns a frozen coordinate independent of other arrivals. This is a new map version, not zero drift relative to the old atlas.',
            roles='Same4096 exposed dev and1024 calibration queries; clean65536/262144 references and fixed65536 targets under262144 competition. No confirmation or sealed reserve. All inherited support and fitting costs remain visible.',
            paths='64 training-only endpoint pairs selected at8 last-level splits,8 pairs each, with unique endpoints and stable-ID tie handling;65 normalized source-interpolation points each. No assumption every path crosses a window. Primary all-path max-step jumps; crossing/within-window steps separate; bootstrap clusters paths sharing endpoint families. Source interpolation is synthetic diagnostic evidence, not collected data or perceptual validation.',
            profiles='Full quality/tail/zero/coverage/inverse-budget/source-excess/density profile; same-point root residual and sampled path motion; fixed-target competition; postplacement and lookup costs explicitly scoped. Samepoint residual shrinkage is algebraic, not a discovery or sufficient seam gate.',
            gates=dict(useful_B15_lower=.005,B2000_lower_guard=-.005,zero_B15_upper_guard=.01,interpretation='Exploratory quality margins only. No perceptual acceptance threshold or promotion; inconclusive/resource-limited outcomes stay unresolved.'),
            forecast=dict(new_cpu_core_hours_bound=newcpu/3600,new_gpu_stage_hours_bound=newgpu/3600,new_disk_gib_bound=.2,
                campaign_cpu_core_hours_full_bound=(cpu+newcpu)/3600,campaign_gpu_stage_hours_full_bound=(gpu+newgpu)/3600),
            stopping='One fixed taper and two candidate scopes, no bandwidth sweep. Exact qualification before outcomes. Score calibration cost gates4xpilot+60; explicit specs use window600/2400s and global300/600s. Trajectories900s. Failure leaves the scoped question unresolved. All36-hour/global limits remain.'))
        def add(ds,action,args,seconds,disk,outputs,deps=(),gpu=False,threads=2,memory=8):
            name='32-seam-'+action+'-'+ds+('-'+'-'.join(map(str,args)) if args else '')
            argv=[action,*([ds] if ds!='shared' else []),*map(str,args)] if action in ('qualify','prepare','project','trajectory') else ['dispatch',action,ds,*map(str,args)]
            j=spec(name,MODULE+'.seam_taper',argv,threads=threads,memory=memory,seconds=seconds,disk=disk,gpu=gpu,
                outputs=outputs,card='U8',experiment=EXPERIMENT,registration=REG,sources=sources)
            j['research_phase']='larger_followup';j['priority']=40
            if gpu:j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
            enqueue(j,deps)
        add('shared','qualify',[],180,.001,[QUAL])
        for ds in inputs:
            out=directory(ds)
            add(ds,'prepare',[],90,.002,[out/'prepare.json'],[dict(path=str(QUAL),status='passed')])
            add(ds,'project',[],180,.015,[out/'projection.json'],[dict(path=str(out/'prepare.json'),status='complete')])
            for pop in POPULATIONS:
                for model in MODELS:add(ds,'score',[pop,model],score_seconds(pop,model),.003,[out/(pop+'-'+model+'.json')],[dict(path=str(out/'projection.json'),status='complete')])
                add(ds,'compare',[pop],300,.003,[out/(pop+'-contrasts.json')],[dict(path=str(out/(pop+'-'+model+'.json')),status='complete') for model in MODELS])
            add(ds,'density',[],180,.003,[out/'density-contrasts.json'],[dict(path=str(out/(pop+'-'+model+'.json')),status='complete') for pop in POPULATIONS for model in MODELS])
            add(ds,'movement',[],180,.003,[out/'movement.json'],[dict(path=str(out/'projection.json'),status='complete')])
            add(ds,'trajectory',[],900,.015,[out/'trajectory.json'],[dict(path=str(out/'prepare.json'),status='complete')],gpu=True,threads=4,memory=8)
    print(json.dumps(read(REG)['forecast'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
