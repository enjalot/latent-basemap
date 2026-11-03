"""H14: more unseen points in the same persistent overview/local maps."""
from .common import *
from . import window_population as old, window_population_partition_score_v2 as exact
from . import overview_detail_dimension as detail, native_support as native
from . import hierarchy_atlas as atlas,hierarchy_math as geometry,hierarchy_windows_v2 as spatial
from . import anchor_dimension_kernel as kernel,anchor_objective as arrival,capacity_dimension
from .jobs import spec,enqueue
from experiments.universality_capacity_20261028 import sources,observed_training
from experiments.benchmark_20261019 import truth
import numpy as np
import sys,time

REG=ROOT/'registrations/hierarchy-window-four-million-v1.json'
QUAL=ROOT/'reports/hierarchy-window-four-million-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-window-four-million-enrollment-v1.json'
RETIREMENT=ROOT/'retentions/completed-wide-density-v1/complete.json'
EXPERIMENT='UC-B2-H14-window-four-million-v1'
SMALL,LARGE=1000000,4000000
POPULATIONS=('1000000','4000000','4000000-fixed1000000')
D2=('overview_window','local_anchor_overview','local_bary','local_attraction')
D3=('d3_barycenter','d3_attraction')
KEYS=dict(overview_window='global',local_anchor_overview='root_local_anchors',local_bary='local',local_attraction='attraction',d3_barycenter='local',d3_attraction='attraction')


def directory(ds):return ROOT/'hierarchy'/ds/'window-four-million-v1'
def dimension(model):return 3 if model in D3 else 2
def models(dim):return D2 if int(dim)==2 else D3


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def qualify():
    r=registry()
    for b in r['qualifications'].values():assert read(checked(b))['status']=='passed'
    assert read(checked(r['cache_retirement']))['status']=='complete'
    immutable(QUAL,dict(status='passed',registration=bind(REG),inherited_qualifications=r['qualifications'],
        new_projection_checks='Whole/reordered/singleton/mixed calibration parity; exact old1Mreference/all5120query output/owner/statistics parity in each included dimension; fixedsourcePCA digests for everyMONETread.',
        scope='Unchanged qualified source-anchor/placement/rank kernels. New spatial-lookup benchmark has its own independent qualification and does not gate quality profiles.',completed_utc=now()))


def prepare(ds):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';inp=r['inputs'][ds];out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    prior=read(checked(inp['old_prepare']));roles=dict(np.load(checked(prior['roles'])))
    source=sources.Source(ds);ref=source.role('reference_clean',LARGE);ri=np.asarray(ref.ids,np.uint32)
    assert np.array_equal(ri[:SMALL],roles['reference_ids'])
    assert np.array_equal(ri,np.load(checked(inp['retained_reference_ids'])))
    roles['reference_ids']=ri;qi=np.asarray(roles['query_ids'],np.int64)
    assert not np.isin(qi,ri).any() and len(roles['selected_positions'])==1024
    manifests={key:checked(inp[key]) for key in ('small_truth','current_truth','fixed_truth')}
    ts={key:observed_training.load_truth(path.parent) for key,path in manifests.items()}
    for key,tr in ts.items():
        n=SMALL if key=='small_truth' else LARGE
        assert tr['query_ids_sha256']==truth.array_sha256(qi)
        assert tr['reference_ids_sha256']==truth.array_sha256(ri[:n].astype(np.int64))
        assert tr['reference_ids_set_sha256']==truth.array_sha256(np.sort(ri[:n].astype(np.int64)))
    for key in ('offsets','ids','weights','cutoff','eligible_counts'):assert np.array_equal(ts['small_truth'][key],ts['fixed_truth'][key]),key
    path=out/'roles.npz';np.savez_compressed(path,**roles)
    immutable(out/'prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,roles=bind(path),inherited=inp,
        **{key:inp[key] for key in manifests},exact_fixed1m_target_arrays=True,
        old_roles=inp['old_prepare'],retired_h6_reference_ids_exact=True,source_bindings=source.source_bindings,
        role_scope='Samefrozen1024densitydevelopment families and5120totalquery IDs; onlycleanreferenceprefix grows1M→4M. Existingqualified current4M/fixed1Mtruth reused unchanged.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def project(ds,dim):
    start=time.monotonic();dim=int(dim);r=registry();assert dim in r['dimensions'][ds];inp=r['inputs'][ds];out=directory(ds)
    pre=read(out/'prepare.json');roles=np.load(checked(pre['roles']));source,support,x=atlas.support(ds)
    tree=np.load(checked(read(checked(inp['overview_prepare']))['router']));owner=tree['training_owner']
    root=np.load(checked(read(checked(inp['global_fit']))['coordinates']))
    local=np.load(checked(read(checked(inp[f'local_fit_d{dim}']))['coordinates']))
    state=np.load(checked(read(checked(inp['arrival_prepare']))['serving_state']));candidates=state['negative_candidates']
    prior=np.load(checked(read(checked(inp[f'old_projection_d{dim}']))['arrays']))
    old2=np.load(checked(read(checked(inp['old_projection_d2']))['arrays']))
    a,b=r['kernel']['a'],r['kernel']['b'];before=[atlas.sha_bytes(v) for v in (root,local)]
    q,pos,_=atlas.query_pack(ds,atlas.registry());qx=q['vectors'][pos];qi=np.asarray(roles['query_ids'],np.int64)
    def place(v,ids):
        nn,dd=old.fast.nearest(v,x,ids,support.ids);rz=geometry.interpolation(root,nn,dd)
        labels=spatial.route(rz,tree,4)-16;nn,dd=atlas.local_search(x,v,support.ids,ids,owner,labels)
        result=dict(owner=labels,global_coordinate=rz,local=geometry.interpolation(local,nn,dd))
        result['attraction'],result['stats']=kernel.place(local,nn,dd,labels,candidates,a,b,0.)
        if dim==2:result['root_local_anchors']=geometry.interpolation(root,nn,dd)
        return result
    # A large fixed repeated-calibration batch amortizes per-call setup. The
    #1024distinct approved calibration arrivals are unchanged and all retained.
    cal=np.arange(4096,5120);bulk=np.tile(cal,16);timings=[]
    for repeat in range(2):
        tick=time.monotonic();value=place(np.ascontiguousarray(qx[bulk]),np.ascontiguousarray(qi[bulk]));timings.append(time.monotonic()-tick)
        if repeat:
            for key in value:assert np.array_equal(value[key],first[key]),key
        first=value
    for key,oldkey in [('local','local'),('attraction','attraction')]:assert np.array_equal(value[key],prior['queries_'+oldkey][bulk]),key
    assert np.array_equal(value['global_coordinate'],old2['queries_global'][bulk]) and np.array_equal(value['owner'],old2['query_owner'][bulk])
    assert np.array_equal(value['stats'],prior['optimizer_attraction'][bulk])
    inherited_read=read(checked(inp['old_projection_d2']))['reference_loading_seconds']
    forecast=4*timings[-1]*(LARGE+len(qx))/len(bulk)+2*inherited_read*(LARGE/SMALL)+180
    bound=r['projection_seconds'];cost=out/f'projection-d{dim}-cost.json'
    immutable(cost,dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',registration=bind(REG),
        distinct_calibration_rows=1024,executed_calibration_rows=len(bulk),cold_seconds=timings[0],warm_seconds=timings[1],
        prior1m_reference_read_seconds=inherited_read,forecast_remaining_seconds=forecast,bound_seconds=bound,
        formula='4*warm16384placement*(4M+5120)/16384 +2*old1Msource read*4 +180. Repeatedcalibration rows estimatebatchedexecutioncost,not new data orqualityreplication.',created_utc=now()))
    assert forecast<bound-(time.monotonic()-start)
    arrays={};value=place(qx,qi)
    for key in ('local','attraction'):arrays['queries_'+key]=value[key]
    arrays['optimizer_attraction']=value['stats'];arrays['query_owner']=value['owner'].astype(np.uint8)
    if dim==2:
        arrays['queries_global']=value['global_coordinate'];arrays['queries_root_local_anchors']=value['root_local_anchors']
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
        witness=place(np.ascontiguousarray(qx[ix]),np.ascontiguousarray(qi[ix]))
        for key in value:assert np.array_equal(witness[key],value[key][ix]),key
    for key in ('local','attraction'):assert np.array_equal(value[key],prior['queries_'+key]),key
    assert np.array_equal(value['stats'],prior['optimizer_attraction'])
    assert np.array_equal(value['owner'],old2['query_owner']) and np.array_equal(value['global_coordinate'],old2['queries_global'])
    assert np.array_equal(value['global_coordinate'],np.load(checked(inp['retained_global_d2_queries'])))
    output_keys=['local','attraction']+(['global','root_local_anchors'] if dim==2 else [])
    for key in output_keys:arrays['reference_'+key]=np.empty((LARGE,dim if key in ('local','attraction') else 2),np.float32)
    arrays['reference_owner']=np.empty(LARGE,np.uint8);reference_stats=np.empty((LARGE,9),np.float64)
    ref=source.role('reference_clean',LARGE);assert np.array_equal(ref.ids,roles['reference_ids']);order=np.argsort(ref.rows,kind='stable')
    load_s=place_s=0.;digest=hashlib.sha256()
    for begin in range(0,LARGE,20000):
        ix=order[begin:begin+20000];tick=time.monotonic();v=ref[ix];load_s+=time.monotonic()-tick
        digest.update(ix.tobytes());digest.update(v.tobytes())
        tick=time.monotonic();placed=place(v,ref.ids[ix]);place_s+=time.monotonic()-tick
        for key in output_keys:arrays['reference_'+key][ix]=placed['global_coordinate' if key=='global' else key]
        arrays['reference_owner'][ix]=placed['owner'];reference_stats[ix]=placed['stats']
        mask=ix<SMALL
        assert np.array_equal(placed['global_coordinate'][mask],old2['reference_global'][ix[mask]])
        if begin%200000==0:write(out/f'projection-d{dim}-live.json',dict(status='running',rows_completed=begin+len(ix),total_rows=LARGE,source_read_seconds=load_s,placement_seconds=place_s,updated_utc=now()))
    for key in ('local','attraction'):assert np.array_equal(arrays['reference_'+key][:SMALL],prior['reference_'+key]),key
    if dim==2:
        for key in ('global','root_local_anchors'):assert np.array_equal(arrays['reference_'+key][:SMALL],old2['reference_'+key]),key
    assert np.array_equal(arrays['reference_owner'][:SMALL],old2['reference_owner'])
    assert before==[atlas.sha_bytes(v) for v in (root,local)]
    path=out/f'projection-d{dim}.npz';np.savez_compressed(path,**arrays)
    with np.load(path) as loaded:
        for key,v in arrays.items():assert np.array_equal(loaded[key],v),key
    immutable(out/f'projection-d{dim}.json',dict(status='complete',registration=bind(REG),dataset=ds,dimensions=dim,arrays=bind(path),preparation=bind(out/'prepare.json'),
        reference_rows=LARGE,queries=len(qi),fits={key:inp[key] for key in ('global_fit',f'local_fit_d{dim}')},
        old_projection=inp[f'old_projection_d{dim}'],all_old1m_reference_and5120query_coordinates_owners_exact=True,
        query_optimizer_statistics_exact=True,singleton_reverse_mixed_duplicate_reload_exact=True,training_coordinates_unchanged=True,
        reference_ids_sha256=truth.array_sha256(np.asarray(ref.ids,np.int64)),reference_owner_sha256=atlas.sha_bytes(arrays['reference_owner']),source_stream_sha256=digest.hexdigest(),
        source_read_seconds=load_s,placement_seconds=place_s,optimizer_statistics=dict(queries=arrival.statistics(arrays['optimizer_attraction']),references=arrival.statistics(reference_stats)),
        source_pca_verified_rows=source.verified_rows,storage_scope='Newprojection only; retiredH6fullreferencecoordinatecacheisnot read orclaimedrecovered. SourcevectorsandNNarraysremainRAMonly;20k sortedsourceblocks are scattered intooriginalroleorder.',
        timing_scope='Includesnewsource reads andindependent root/routing/local insertion. Separate2D/3Djobs deliberatelycharge repeated source/search work to preserve independent validity/cost failures. No fresh fit or source truth.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def dispatch(action,*args):
    from . import window_population_four_million_evaluate as evaluation
    getattr(evaluation,action)(*args)


def register():
    from . import window_population_four_million_evaluate as evaluation,window_spatial_lookup as lookup
    from .scheduler_v3 import admission_lock,campaign_disk_used
    from .operational import contract
    import shutil
    assert not REG.exists();assert read(RETIREMENT)['status']=='complete'
    inputs={};dims={};omissions=[];retained=read(ROOT/'retentions/completed-state-v1/complete.json')['retained_members']
    for ds in ('openalex','monet'):
        before=old.registry()['inputs'][ds];folder=old.directory(ds);h13=detail.directory(ds);h6=native.directory(ds)
        receipt=ROOT/'jobs'/f'40-overview-detail3d-project-{ds}'/'receipt.json';assert receipt.exists(),'Wait forH13projection terminalattempt beforefreezingdimensionalroster'
        valid=(h13/'projection.json').exists() and read(h13/'projection.json')['status']=='complete'
        dims[ds]=[2,3] if valid else [2]
        inp=dict(old_prepare=bind(folder/'prepare.json'),old_projection_d2=bind(folder/'projection.json'),overview_prepare=before['overview_prepare'],global_fit=before['global_fit'],
            local_fit_d2=before['local_fit'],arrival_prepare=before['arrival_prepare'],old_overview_projection=before['projection'],
            small_truth=bind(h6/'truth-1000000/truth.json'),current_truth=bind(h6/'truth-4000000/truth.json'),fixed_truth=bind(h6/'truth-fixed1000000-at4000000/truth.json'),
            retained_reference_ids=next(item['retained'] for item in retained if item['member']=='reference_ids.npy' and f'/{ds}/' in item['original_container']['path']),
            retained_global_d2_queries=next(item['retained'] for item in retained if item['member']=='queries_d2_small.npy' and f'/{ds}/' in item['original_container']['path']),
            inherited_global_projection=bind(h6/'projection.json'),old_local_profiles={},global_profiles={})
        for model in D2:inp['old_local_profiles'][model]=bind(exact.directory(ds)/('1000000-'+model+'.json'))
        if valid:
            inp['old_projection_d3']=bind(h13/'projection.json');inp['local_fit_d3']=bind(h13/'local-fit.json')
            for model,oldmodel in [('d3_barycenter','local_bary'),('d3_attraction','local_attraction')]:
                p=h13/('1000000-'+oldmodel+'.json')
                attempt=ROOT/'jobs'/f'40-overview-detail3d-score-{ds}-1000000-{oldmodel}'/'receipt.json'
                assert attempt.exists(),'Wait forH13matched1Mprofile attempt toterminate'
                if p.exists():inp['old_local_profiles'][model]=bind(p)
                else:omissions.append(dict(dataset=ds,model=model,scope='1Mmatchedbaseline/densityeffect',terminal_attempt=bind(attempt),reason='No valid1Mprofile; new4Mprofile maystill be investigated'))
        else:omissions.append(dict(dataset=ds,scope='native3Dlocal4M',terminal_attempt=bind(receipt),reason='No validH13geometry/placement projection. Independent2D4Mroster retained.'))
        for pop in POPULATIONS:
            inp['global_profiles'][pop]={f'global_d{dim}':bind(h6/(pop+f'-d{dim}_small.json')) for dim in (2,3)}
        inputs[ds]=inp
    parents=[old.REG,exact.REG,detail.REG,native.REG]
    paths=[str(__file__),evaluation.__file__,lookup.__file__]
    for p in parents:paths += [v['path'] for v in read(p)['sources']]
    paths=list(dict.fromkeys(map(str,paths)))
    quals=dict(exact_owner_ranks=bind(exact.QUAL),source_selection=bind(old.fast.QUAL),placement=bind(ROOT/'reports/hierarchy-anchor-dimension-qualification-v1.json'))
    jobs=[]
    def need(path,status='complete'):return dict(path=str(path),**({} if status is None else dict(status=status)))
    def draft(action,ds='shared',args=(),seconds=180,threads=2,memory=8,disk=.004,gpu=False,outputs=(),deps=()):
        jid='42-window4m-'+action+'-'+ds+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=jid,action=action,dataset=ds,args=list(args),seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,outputs=list(map(str,outputs)),dependencies=list(deps)))
        return ROOT/'jobs'/jid/'receipt.json'
    draft('qualify',seconds=180,outputs=[QUAL])
    draft('lookup_qualify',seconds=180,memory=2,outputs=[lookup.QUAL])
    for ds in inputs:
        out=directory(ds)
        draft('prepare',ds,seconds=180,disk=.025,outputs=[out/'prepare.json'],deps=[need(QUAL,'passed')])
        draft('reuse',ds,seconds=240,disk=.008,outputs=[out/'baseline-subsets.json'],deps=[need(out/'prepare.json')])
        project_receipts=[];score_receipts={pop:[] for pop in POPULATIONS[1:]}
        for dim in dims[ds]:
            project=out/f'projection-d{dim}.json'
            project_receipt=draft('project',ds,[str(dim)],seconds=2700,threads=4,memory=14,disk=.16 if dim==2 else .13,gpu=True,outputs=[project],deps=[need(out/'prepare.json')]);project_receipts.append(project_receipt)
            for pop in POPULATIONS[1:]:
                for model in models(dim):
                    score_receipts[pop].append(draft('score',ds,[pop,model],seconds=1800,memory=12,outputs=[out/(pop+'-'+model+'-attempt.json')],deps=[need(project_receipt,None)]))
        for pop in POPULATIONS[1:]:
            draft('compare',ds,[pop],seconds=240,outputs=[out/(pop+'-contrasts.json')],deps=[need(out/'baseline-subsets.json'),*[need(p,None) for p in score_receipts[pop]]])
        draft('density',ds,seconds=300,outputs=[out/'density-contrasts.json'],deps=[need(out/(pop+'-contrasts.json')) for pop in POPULATIONS[1:]])
        draft('lookup',ds,seconds=900,memory=16,outputs=[out/'spatial-lookup.json'],deps=[need(lookup.QUAL,'passed'),*[need(p,None) for p in project_receipts]])
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[]
        for qp in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(qp)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
        peak=actual+sum(j['disk_gib'] for j in pending)+sum(j['disk'] for j in jobs)+.02+.2
        assert peak<6
        for v in ('/data','/data2'):assert shutil.disk_usage(v).free/GIB>=60
        assert shutil.disk_usage('/data').free/GIB-(peak-actual)>=60 and shutil.disk_usage('/').free/GIB>=20
        serial=sum(j['seconds']+20 for j in jobs)
        gpu_seconds=sum(j['seconds']+20 for j in jobs if j['gpu'])
        score_jobs=[j for j in jobs if j['action']=='score']
        other_seconds=sum(j['seconds']+20 for j in jobs if not j['gpu'] and j['action']!='score')
        # Upper forecast: serialize every pre-existing job, all new GPU projects,
        # and all non-score tasks. Then process scores in conservative four-job
        # CPU waves. Only this last phase overlaps:4*(2+1)=12CPU/48GiB, below24/96.
        # This is an admission forecast, not a promise against external contention.
        import math
        older_seconds=sum(j['seconds']+20 for j in pending)
        wave_seconds=math.ceil(len(score_jobs)/4)*max([j['seconds']+20 for j in score_jobs],default=0)
        schedule_seconds=older_seconds+gpu_seconds+other_seconds+wave_seconds
        assert all(j['threads']==2 and j['memory']==12 and not j['gpu'] for j in score_jobs)
        cutoff=datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        assert datetime.now(timezone.utc).timestamp()+schedule_seconds<cutoff
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),parents=[bind(p) for p in parents],
            sources=[bind(p) for p in paths],inputs=inputs,dimensions=dims,omissions=omissions,qualifications=quals,cache_retirement=bind(RETIREMENT),
            kernel=old.registry()['kernel'],projection_seconds=2700,score_seconds=1800,model_order=[*D2,*D3],
            hypothesis='Fixedlocalmaps retain relative utility at1M butlosefine detail. Growingto4Mwithoutrefittingtests their operatingrange,dimension/arrival contributions,andfixedtargetcompetition independentlyofchangedneighbors.',
            identifiability='Same2Doverview,16windows,65,536training support,source15graphs/anchors andfrozen2D/3Dlocalfits. Four2Dcontrols remain; both3Dcells included iffH13projectionvalid,neverselectedbyquality. Current4Mtargets vsfixed1Mtargets. Allold1Mcoordinates/allqueryoutputs mustmatch bitwise. Samecohort/coverage/candidate/owner identity fordimensionalpairs.',
            roles='ExactlyH12/H13frozen1024exposed densitydevelopment families;1024distinct calibrationarrivals,16repetitionsforbatchedprojectioncostonly. H6current4M/fixed1Mtruth andglobalnativeprofiles inherited. No newconfirmation,reserve,fit/drawreplication,dataset orsourcegraph.',
            cache_history='H6fullreferencecoordinatecachewasexplicitlyretired; retainedquery/IDmembers,truths,models andscores remain. Newsource/anchor/coordinate work ischarged. OriginalH6fullcoordinatebytes are neitherconsumed norclaimedverified/recovered.',
            contrasts=['window_filter','restricted_anchor_insertion','local_geometry','arrival_objective_2d','local_system_2d','arrival_objective_3d','dimension_barycenter','dimension_attraction','dimension_and_arrival','dimension_objective_interaction'],
            projection='Independent2D/3Dleasedjobs. Readsource/PCA insortedphysical20kblocks,scattercoordinates intofrozenroleorder. Reconstructallold1Moutputs. No sourcevectors/NNarrayspersist. Calibration gate4*warm16384placementextrapolation+2*old1Mread*4+180; fixed2700sbound.',
            evaluation='Exactper-ownerFP64ranks withfull-populationbudget/source denominators. Sixbudgets,conditional2000familyintervals,zero/tails/coverage/unreachable/inversebudget/sourceexcess/density/collisions andsource/overviewcohorts. Samegates asH12; missingcells unresolved. Score attempts depend on terminal dimension-project receipts, not valid projection artifacts; invalid dimensions emit explicit unavailable-attempt records so independent comparisons can finish. Existingglobal2D/3Dcontext profiles areidentity-subset,notrerun.',
            spatial_lookup='IndependentCPUqualification andbenchmark ofstaticmap-neighbor lookup at1M/4Mcoordinates. Allvalidsixmaps,window-specific indices,1/32/256/1024calibrationqueries,B15/B250/B2000,3orderedwarmobservations. Real16query densewitness uses firstcalibrationmemberperowner,thenearliestremainingcalibrationrows;selectionusesonlyfrozenowneridentity. Reportload/indexbuild andquery costs separatelyfromsourceinsertion. No high-dimensionalreranking,coordinatechanges,sourcequalityselection,render/network orlatency-tailclaim.',
            gates=old.registry()['gates'],promotion='Not assessed',
            stopping='Oneboundedattemptpernewcell. Source/parityfailureinvalidatesthatbranchonly. Score4*cal256extrapolation+60mustfit1800s. No retries,rostershrinking,tuning orboundincrease. Lookupqualificationfailuredoesnotblockquality. Costsremaincharged; deadlinewins overunresolved comparisons.',
            forecasts=dict(**bounds,new_retained_gib_bound=.81,actual_storage_gib=actual,all_other_full_disk_reservations_gib=sum(j['disk_gib'] for j in pending),
                all_new_stage_disk_reservations_gib=sum(j['disk'] for j in jobs),remaining_presentation_metadata_gib=.02,prospective_storage_with_all_reservations_and_closeout_gib=peak,all_new_stages_serial_seconds=serial,
                deadline_forecast=dict(older_unfinished_stages_serial_seconds=older_seconds,new_gpu_stages_serial_seconds=gpu_seconds,
                    new_other_stages_serial_seconds=other_seconds,score_waves_four_workers_seconds=wave_seconds,total_seconds=schedule_seconds,
                    score_concurrency=4,score_aggregate_accounted_cpu_threads=12,score_aggregate_reserved_memory_gib=48,
                    scope='Conservative phased admission forecast; all old/new non-score work serial, only four equal-bound CPU score workers overlap. Actual controller independently enforces24CPU/96GiB,storage floors and earlier deadline cutoffs. External delays may leave comparisons unresolved.'),
                resource_scope='Allunfinishedfullbounds+actualbytes+.2GiBcloseout. Completedcache-retirementreceipt requiredbeforeadmission. Newsource/PCA/targetscoring andfailurescharged; oldtruth/fits/profiles inherited separately.'),stages=jobs))
        for d in jobs:
            action=d['action'];args=[] if d['dataset']=='shared' else [d['dataset'],*d['args']]
            module=MODULE+'.window_population_four_million';argv=[action,*args]
            if action in ('reuse','score','compare','density'):argv=['dispatch','score_attempt' if action=='score' else action,*args]
            if action in ('lookup','lookup_qualify'):module=MODULE+'.window_spatial_lookup';argv=['run',d['dataset']] if action=='lookup' else ['qualify']
            j=spec(d['id'],module,argv,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],outputs=d['outputs'],card='U8',experiment=EXPERIMENT,registration=REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']=36
            if d['gpu']:j['env']={'CUBLAS_WORKSPACE_CONFIG':':4096:8','NVIDIA_TF32_OVERRIDE':'0'}
            enqueue(j,[need(ENROLLED),*d['dependencies']])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[j['id'] for j in jobs],forecast=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
