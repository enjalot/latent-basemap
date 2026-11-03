"""Native3D detail in unchanged2D overview windows at one million arrivals."""
from .common import *
from . import hierarchy_atlas as atlas, hierarchy_math as geometry, hierarchy_windows_v2 as spatial
from . import hierarchy_detail_fit as fitting, hierarchy_fit as fitting2d
from . import hierarchy_overview_charts as overview, anchor_dimension_kernel as kernel
from . import window_population as population, window_population_partition_score_v2 as exact
from . import anchor_objective as arrival, capacity_dimension
from .jobs import spec, enqueue
import inspect
import numpy as np
import sys,time

REG=ROOT/'registrations/hierarchy-overview-detail-dimension-v1.json'
QUAL=ROOT/'reports/hierarchy-overview-detail-dimension-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-overview-detail-dimension-enrollment-v1.json'
EXPERIMENT='UC-B2-H13-overview-detail-dimension-v1'
SMALL,LARGE=population.SMALL,population.LARGE
POPULATIONS=population.POPULATIONS
MODELS=('local_bary','local_attraction')
KEYS=dict(local_bary='local',local_attraction='attraction')
ORDER=('d2_barycenter','d2_attraction','d3_barycenter','d3_attraction')
CONTRASTS={'objective_2d':[-1,1,0,0],'objective_3d':[0,0,-1,1],
    'dimension_barycenter':[-1,0,1,0],'dimension_attraction':[0,-1,0,1],
    'dimension_objective_interaction':[1,-1,-1,1],'combined_change':[-1,0,0,1]}


def directory(ds):return ROOT/'hierarchy'/ds/'overview-detail-dimension-v1'
def score_seconds(population):return 600 if population=='262144' else 1200


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def qualify():
    r=registry()
    expected=inspect.getsource(fitting2d.fit_layout).replace('n_components=2','n_components=3').replace('z.shape==(len(x),2)','z.shape==(len(x),3)')
    assert inspect.getsource(fitting.fit_layout)==expected
    for b in r['qualifications'].values():assert read(checked(b))['status']=='passed'
    for ds,inp in r['inputs'].items():
        assert read(checked(inp['population_projection']))['all_original_queries_and262144_references_bitwise_equal']
        for pop,models in inp['controls'].items():
            for b in models.values():assert read(checked(b))['status']=='complete'
    immutable(QUAL,dict(status='passed',registration=bind(REG),unchanged_previously_qualified_kernels=r['qualifications'],
        native_fit_function_diff='Only dimension2→3 and expected output shape.',
        required_real_projection_control='All1Mreference and5120query owner/root/2Dbary/2Dattraction coordinates must exactly reproduce H12 before any3D scoring.',
        scope='Reuse retained numerical qualifications for unchanged fitting, dimension-general placement and exact masked3D ranks; no fit/draw replication.',completed_utc=now()))


def fit(ds):
    from threadpoolctl import threadpool_limits
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';inp=r['inputs'][ds];out=directory(ds)
    prepared=read(checked(inp['overview_prepare']));tree=np.load(checked(prepared['router']));owner=tree['training_owner']
    graphs=np.load(checked(read(checked(inp['graphs']))['graphs']));before=read(checked(inp['local_fit2d']))
    source,role,x=atlas.support(ds);assert atlas.sha_bytes(x)==prepared['support_sha256']
    z=np.empty((len(x),3),np.float32);cells=[]
    for label in range(16):
        rows=np.flatnonzero(owner==label);nn=graphs['local_indices'][rows];assert np.all(owner[nn]==label)
        inv=np.full(len(x),-1,np.int32);inv[rows]=np.arange(len(rows));nn=inv[nn];assert (nn>=0).all()
        folder=out/'fits'/str(label)
        with threadpool_limits(limits=2):coords,receipt=fitting.fit_layout(x[rows],nn,graphs['local_distances'][rows],folder)
        prior=read(checked(before['cells'][label]['receipt']))
        assert receipt['graph_nonzero_edges']==prior['graph_nonzero_edges'] and receipt['fuzzy_weight_sum']==prior['fuzzy_weight_sum']
        z[rows]=coords;cells.append(dict(label=label,receipt=bind(folder/'fit.json'),matched2d=before['cells'][label]['receipt']))
        write(out/'fit-live.json',dict(status='running',completed_charts=len(cells),updated_utc=now()))
    path=out/'local-coordinates.npy';np.save(path,z)
    immutable(out/'local-fit.json',dict(status='complete',registration=bind(REG),dataset=ds,coordinates=bind(path),cells=cells,
        training_rows=len(x),dimensions=3,graphs=inp['graphs'],matched2d=inp['local_fit2d'],exact_fuzzy_work_identity=True,
        elapsed_seconds=time.monotonic()-start,source_pca_verified_rows=source.verified_rows,completed_utc=now()))
    source.close()


def transform(z,owner,t):
    return (t['scale'][owner,None]*np.einsum('ni,nij->nj',np.asarray(z,np.float64),t['rotation'][owner],optimize=False)+t['translation'][owner]).astype(np.float32)


def project(ds):
    start=time.monotonic();r=registry();inp=r['inputs'][ds];out=directory(ds)
    pre=read(checked(inp['population_prepare']));roles=np.load(checked(pre['roles']))
    old=np.load(checked(read(checked(inp['population_projection']))['arrays']))
    source,support,x=atlas.support(ds);tree=np.load(checked(read(checked(inp['overview_prepare']))['router']));owner=tree['training_owner']
    root=np.load(checked(read(checked(inp['global_fit']))['coordinates']))
    local2=np.load(checked(read(checked(inp['local_fit2d']))['coordinates']))
    local3=np.load(checked(read(out/'local-fit.json')['coordinates']))
    serving=np.load(checked(read(checked(inp['arrival_prepare']))['serving_state']));candidates=serving['negative_candidates']
    a,b=r['kernel']['a'],r['kernel']['b'];before=[atlas.sha_bytes(z) for z in (root,local2,local3)]
    q,pos,_=atlas.query_pack(ds,atlas.registry());qx=q['vectors'][pos];qi=roles['query_ids']
    rms=np.asarray([np.sqrt(np.square(local3[owner==label].astype(np.float64)-local3[owner==label].astype(np.float64).mean(0)).sum(1).mean()) for label in range(16)])
    assert (rms>0).all();root3=np.column_stack([root,np.zeros(len(root),np.float32)])
    _,t2=geometry.align_charts(local2,root,owner);_,t3=geometry.align_charts(local3,root3,owner)
    def place(v,ids):
        nn,dd=population.fast.nearest(v,x,ids,support.ids);rz=geometry.interpolation(root,nn,dd)
        labels=spatial.route(rz,tree,4)-16
        nn,dd=atlas.local_search(x,v,support.ids,ids,owner,labels)
        b2=geometry.interpolation(local2,nn,dd);a2,s2=kernel.place(local2,nn,dd,labels,candidates,a,b,0.)
        b3=geometry.interpolation(local3,nn,dd);a3,s3=kernel.place(local3,nn,dd,labels,candidates,a,b,0.)
        return dict(root=rz,owner=labels,bary2=b2,attraction2=a2,stats2=s2,local=b3,attraction=a3,stats3=s3)
    timings=[]
    for _ in range(2):
        tick=time.monotonic();place(qx[4096:],qi[4096:]);timings.append(time.monotonic()-tick)
    forecast=4*timings[-1]*(LARGE+len(qx))/1024+240
    immutable(out/'projection-cost.json',dict(status='admitted' if forecast<1500-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),calibration_rows=1024,cold_seconds=timings[0],warm_seconds=timings[1],forecast_remaining_seconds=forecast,
        bound_seconds=1500,formula='4*complete warm1024 placement including2Dcontrol reconstruction*(1M+5120)/1024+240',created_utc=now()))
    assert forecast<1500-(time.monotonic()-start)
    ref=source.role('reference_clean',LARGE);assert np.array_equal(ref.ids,roles['reference_ids'])
    tick=time.monotonic();rx=ref.materialize();load_s=time.monotonic()-tick
    arrays={k:old[k] for k in ('query_ids','query_families','query_owner','reference_ids','reference_owner','query_boundary_margin','overview_query_boundary_margin')}
    costs={};stats={}
    for name,v,ids in (('queries',qx,qi),('reference',rx,ref.ids)):
        tick=time.monotonic();value=place(v,ids);costs[name]=time.monotonic()-tick
        for key,oldkey in (('root','global'),('bary2','local'),('attraction2','attraction')):
            assert np.array_equal(value[key],old[name+'_'+oldkey]),(name,key)
        ok='query_owner' if name=='queries' else 'reference_owner';assert np.array_equal(value['owner'],old[ok])
        for key in ('local','attraction'):arrays[name+'_'+key]=value[key]
        stats[name]=arrival.statistics(value['stats3'])
        if name=='queries':
            assert np.array_equal(value['stats2'],old['optimizer_attraction'])
            arrays['optimizer_attraction']=value['stats3']
            for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
                check=place(np.ascontiguousarray(v[ix]),np.ascontiguousarray(ids[ix]))
                for key in value:assert np.array_equal(check[key],value[key][ix]),key
            for dim,t in ((2,t2),(3,t3)):
                for mode,key in (('barycenter','bary2' if dim==2 else 'local'),('attraction','attraction2' if dim==2 else 'attraction')):
                    arrays[f'queries_d{dim}_{mode}_aligned']=transform(value[key],value['owner'],t)
    # Same-point original sibling diagnostic; sibling coordinates do not enter ranking.
    labels=old['query_owner']^1;nn,dd=atlas.local_search(x,qx,support.ids,qi,owner,labels)
    for dim,layout,t in ((2,local2,t2),(3,local3,t3)):
        bary=geometry.interpolation(layout,nn,dd);attr,_=kernel.place(layout,nn,dd,labels,candidates,a,b,0.)
        for mode,z in (('barycenter',bary),('attraction',attr)):arrays[f'queries_d{dim}_{mode}_sibling_aligned']=transform(z,labels,t)
    assert before==[atlas.sha_bytes(z) for z in (root,local2,local3)]
    path=out/'projection.npz';np.savez_compressed(path,**arrays)
    with np.load(path) as loaded:
        for k,v in arrays.items():assert np.array_equal(loaded[k],v),k
    state=out/'serving-state.npz';np.savez_compressed(state,negative_candidates=candidates,chart_rms=rms)
    immutable(out/'prepare.json',dict(pre,registration=bind(REG),inherited_population_preparation=inp['population_prepare'],serving_state=bind(state)))
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,arrays=bind(path),
        local_fit=bind(out/'local-fit.json'),inherited_2d_projection=inp['population_projection'],reference_rows=LARGE,
        all1mreference_and5120query_2d_coordinates_owners_exact=True,original_2d_query_optimizer_stats_exact=True,
        singleton_reverse_mixed_duplicate_reload_exact=True,training_coordinates_unchanged=True,
        placement_seconds=costs,reference_loading_seconds=load_s,optimizer_statistics=stats,
        serving_state=bind(state),timing_scope='Includes full source reads/lookup plusboth2Dcontrol reconstruction and3Dplacement; separate fresh complete serving benchmark follows.',
        seam_scope='Training-only similarity alignment to unchanged2Doverview, embedded in3Dfor3Dcharts. Sibling same-point disagreement is diagnostic, not a shared-frame rank or continuous seam claim. Out-of-plane orientation is a numerical gauge.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


def dispatch(action,*args):
    from . import overview_detail_dimension_evaluate as evaluation
    getattr(evaluation,action)(*args)


def register():
    from . import overview_detail_dimension_evaluate as evaluation,overview_detail_dimension_performance as performance
    from .scheduler_v3 import admission_lock,campaign_disk_used
    from .operational import contract
    import shutil
    p=population.registry();er=exact.registry();inputs={}
    for ds in ('openalex','monet'):
        h5=overview.directory(ds);h12=population.directory(ds);score=exact.directory(ds)
        inputs[ds]=dict(overview_prepare=bind(h5/'prepare.json'),graphs=bind(h5/'graphs.json'),projection=bind(h5/'projection.json'),
            global_fit=bind(h5/'global-fit.json'),local_fit2d=bind(h5/'local-fit.json'),
            population_prepare=bind(h12/'prepare.json'),population_projection=bind(h12/'projection.json'),
            arrival_prepare=bind(arrival.directory(ds,'overview')/'prepare.json'),controls={})
        for pop in POPULATIONS:
            inputs[ds]['controls'][pop]={label:bind(score/(pop+'-'+model+'.json')) for label,model in [('d2_barycenter','local_bary'),('d2_attraction','local_attraction')]}
    quals=dict(native3d=bind(ROOT/'reports/hierarchy-native3d-detail-qualification-v1.json'),
        placement=bind(ROOT/'reports/hierarchy-anchor-dimension-qualification-v1.json'),exact_owner_ranks=bind(exact.QUAL))
    paths=[str(__file__),evaluation.__file__,performance.__file__]
    for reg in (population.REG,exact.REG,ROOT/'registrations/hierarchy-native3d-detail-v1.json',ROOT/'registrations/hierarchy-anchor-dimension-v1.json'):
        paths += [v['path'] for v in read(reg)['sources']]
    paths=list(dict.fromkeys(map(str,paths)));jobs=[]
    def need(path,status='complete'):return dict(path=str(path),**({} if status is None else dict(status=status)))
    def draft(action,ds='shared',args=(),seconds=180,threads=2,memory=8,disk=.004,gpu=False,fit=False,outputs=(),deps=()):
        jid='40-overview-detail3d-'+action+'-'+ds+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=jid,action=action,dataset=ds,args=list(args),seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=fit,outputs=list(map(str,outputs)),dependencies=list(deps)))
        return ROOT/'jobs'/jid/'receipt.json'
    draft('qualify',seconds=180,outputs=[QUAL])
    for ds in inputs:
        out=directory(ds)
        draft('fit',ds,seconds=1200,fit=True,disk=.01,outputs=[out/'local-fit.json'],deps=[need(QUAL,'passed')])
        draft('project',ds,seconds=1500,threads=4,memory=12,disk=.07,gpu=True,outputs=[out/'projection.json'],deps=[need(out/'local-fit.json')])
        for pop in POPULATIONS:
            receipts=[]
            for model in MODELS:receipts.append(draft('score',ds,[pop,model],seconds=score_seconds(pop),memory=12,outputs=[out/(pop+'-'+model+'.json')],deps=[need(out/'projection.json')]))
            draft('compare',ds,[pop],outputs=[out/(pop+'-factorial.json')],deps=[need(path,None) for path in receipts])
        draft('density',ds,seconds=300,outputs=[out/'density-contrasts.json'],deps=[need(out/(pop+'-factorial.json')) for pop in POPULATIONS])
        draft('movement',ds,outputs=[out/'movement.json'],deps=[need(out/'projection.json')])
        draft('performance',ds,seconds=600,threads=4,gpu=True,outputs=[out/'performance.json'],deps=[need(out/'projection.json')])
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB
        # All prior numerical atlas/capacity stages are terminal. The only other
        # new roster is a timing-only CPU diagnostic with .01GiB bound.
        pending=[]
        for qp in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(qp)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
        live_pending_disk=sum(j['disk_gib'] for j in pending)
        proposed_disk=sum(j['disk'] for j in jobs)
        current_concurrent_forecast=actual+live_pending_disk+proposed_disk+.2
        storage_barrier=None
        if current_concurrent_forecast>=6:
            # A phase forecast is not live materialized-storage credit. Every
            # new stage waits for this worker's terminal receipt (success OR
            # failure), so its full reservation has closed before any launch.
            blocking=[j for j in pending if j['id']=='41-capacity-full-stream-project-monet']
            assert len(blocking)==1 and blocking[0]['disk_gib']==1.1
            allocated=SECONDARY/'density/monet-A4000000-w2048-d3-s42/serving.npy'
            assert allocated.stat().st_size==92722800*3*4+128
            storage_barrier=ROOT/'jobs'/blocking[0]['id']/'receipt.json'
            pending_disk=live_pending_disk-1.1
        else:pending_disk=live_pending_disk
        # .02GiB allows remaining projection metadata/queries after the full
        # coordinate array's final size is already represented in actualbytes.
        prospective=actual+pending_disk+proposed_disk+.2+.02
        assert prospective<6
        assert shutil.disk_usage('/data').free/GIB-(prospective-actual)>=60 and shutil.disk_usage('/data2').free/GIB>=60
        assert shutil.disk_usage('/').free/GIB>=20
        assert datetime.now(timezone.utc).timestamp()+sum(j['seconds']+20 for j in jobs)<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            inputs=inputs,sources=[bind(p) for p in paths],qualifications=quals,kernel=p['kernel'],query_roles=p['query_roles'],
            hypothesis='Native3Dlocal geometry can reduce within-window crowding at1M unseen references while retaining a fixed2Doverview. A dimension-by-arrival factorial distinguishes added representation value from overlapping improvements in arrival placement.',
            controls='Same65,536training rows,16H5overview owners,source15graphs/fuzzyweights,UMAP0.6/200epochs/min_dist.1/seed42,source15anchors and2Droot. Only native local output dimension changes. Sameepochs is not equalcompute; initialization shape/optimization stream and geometric scale can differ.',
            serving='Persistent unchanged2Doverview with named3Ddetail coordinates. Every arrival is independently inserted against frozen support; existing coordinates never move when candidate populations grow. Distances are only within a window. No query-dependent layout or common3Daxis claim.',
            identifiability='AllH12raw2Dbarycentric/attraction coordinates and owners must exactly reproduce at every old1Mreference/5120query. Reuse complete2Dprofile controls; recomputeonly3D. Four-cell factorial and interaction at262k,1Mcurrent and1Mfixed262ktargets. No dimension-based owner or anchor change.',
            roles='ExactlyH12frozen1024exposed density-development families and1024calibrationqueries. Source truth/metadata/rows reused unchanged. No new confirmation,predecessorreserve,seed/draw replication or fitted/unseen causal-gap claim.',
            optimizer='Unchanged dimension-general H9kernel,zero repulsion,32iterations. Report stops/gradients/loss and chart-normalized movement; no convergence or representation-only causality claim.',
            model_order=ORDER,contrasts=CONTRASTS,gates=p['gates'],promotion='Not assessed',
            evaluation='Sixbudgets/conditional2000familyintervals,zeros,coverage/exclusion,unreachabletargets,inversebudgets,sourceexcess,density/collisions,owner/sourceboundary/overviewboundarycohorts. Currenttarget change vsfixed262ktargetcompetition; exactcoordinate/coverage/monotonicitychecks. Partialfactorials retain missingcells.',
            seams='Training-only alignment of2D/3Dcharts to same2Doverview,3Dtargetpaddedz=0. Parent/child,originalsiblingdisagreement,height and paired dimension differences; rank-deficient plane gives no identifiedout-of-planeorientation. No global-frame ranking,continuous-pan or perceptual-gate claim.',
            performance='New fresh leased workers benchmark unchanged2Doverview plus3Ddetail:source/PCA,globalanchorlookup,routing,localanchors,barycentric/attractionplacement;1/32/256/1024rows,threewarm observations. Sharedhost/order limitations,notlatencytail inference. Encoder,map-neighbor ranking,network/render excluded.',
            stopping='One native fit per dataset; sameboundedrecipe, no tuning.1500sprojection4xwarm1024extrapolation+240. Scores600/1200s with4xcal256extrapolation+60. Noautomaticretry or4Mextension. Scientificfailures scoped; costlimitedcells unresolved.',
            forecasts=dict(**bounds,new_retained_gib_bound=.18,actual_storage_gib=actual,other_unfinished_job_ids=[j['id'] for j in pending],
                other_full_disk_reservations_after_barrier_gib=pending_disk,all_other_current_full_reservations_gib=live_pending_disk,all_new_stage_disk_reservations_gib=proposed_disk,
                current_concurrent_forecast_gib=current_concurrent_forecast,resource_barrier_terminal_receipt=str(storage_barrier) if storage_barrier else None,
                prospective_storage_with_full_reservations_and_closeout_gib=prospective,historical_peak_forecast_gib=5.988732452392579,
                storage_basis='Fresh measured bytes include full allocatedMONETcoordinate array. If concurrent full reservations exceedcap,every new job waits for that projection terminalreceipt,successorfailure. Forecast thenincludes all other fullreservations,allproposedstagereservations,.02GiBmetadataand.2GiBcloseout. No live materialized-storage credit; existing admission guard unchanged.'),stages=jobs))
        for d in jobs:
            action=d['action'];args=[] if d['dataset']=='shared' else [d['dataset'],*d['args']]
            module=MODULE+'.overview_detail_dimension';argv=[action,*args]
            if action in ('score','compare','density','movement'):argv=['dispatch',*argv]
            if action=='performance':module=MODULE+'.overview_detail_dimension_performance';argv=['run',d['dataset']]
            j=spec(d['id'],module,argv,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=d['fit'],outputs=d['outputs'],card='U8',experiment=EXPERIMENT,registration=REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']=35
            if d['gpu']:j['env']={'CUBLAS_WORKSPACE_CONFIG':':4096:8','NVIDIA_TF32_OVERRIDE':'0'}
            enqueue(j,[need(ENROLLED),*([need(storage_barrier,None)] if storage_barrier else []),*d['dependencies']])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[j['id'] for j in jobs],forecast=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
