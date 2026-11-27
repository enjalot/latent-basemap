"""H16: fixed overlapping training contexts beneath an immutable 2D overview."""
from .common import *
from . import overlap_context_kernel as kernel,overlap_ranking as h15,overlap_coverage as h11
from . import hierarchy_atlas as atlas,hierarchy_overview_charts as overview,hierarchy_windows_v2 as spatial
from . import hierarchy_fit as fitting,hierarchy_math as geometry,native_support_fast as fast
from . import anchor_objective as arrival,capacity_dimension
from .jobs import spec,enqueue
from experiments.universality_capacity_20261028 import sources,observed_training
from experiments.benchmark_20261019 import truth
import numpy as np
import time,sys,math,shutil

REG=ROOT/'registrations/hierarchy-overlap-context-v1.json'
QUAL=ROOT/'reports/hierarchy-overlap-context-qualification-v1.json'
GPUQUAL=ROOT/'reports/hierarchy-overlap-context-placement-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-overlap-context-enrollment-v1.json'
EXPERIMENT='UC-B2-H16-fixed-overlapping-contexts-v1'
N=262144
MODELS=('root','root_anchor','bary','attraction')
def directory(ds):return ROOT/'hierarchy'/ds/'overlap-context-v1'
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def prepare(ds):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';inp=r['inputs'][ds];out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    old=np.load(checked(read(checked(inp['overview_projection']))['arrays']))
    tree=np.load(checked(read(checked(inp['overview_prepare']))['router']))
    roster=np.load(checked(read(checked(inp['frame_preparation']))['roster']))
    contexts=h11.hop_distances(roster['edges'])<=1;assert np.array_equal(contexts,contexts.T) and contexts.diagonal().all()
    cp=np.load(checked(read(checked(inp['coverage']))['per_query']))
    assert np.array_equal(contexts[old['query_owner'][:4096]],cp['selections'][:,h11.POLICIES.index('adjacent_union')])
    roles={k:old[k] for k in ('query_ids','query_positions','query_families','reference_ids','query_owner','reference_owner','queries_global','reference_global','query_boundary_margin','overview_query_boundary_margin')}
    roles.update(contexts=contexts,edges=roster['edges'],training_owner=tree['training_owner'],training_ids=tree['training_ids'])
    assert len(roles['reference_ids'])==N and len(roles['query_ids'])==5120
    assert not np.isin(roles['query_ids'],roles['reference_ids']).any()
    counts={role:[len(kernel.member_rows(contexts,owners,c)) for c in range(16)] for role,owners in [('support',tree['training_owner']),('reference',old['reference_owner']),('query',old['query_owner'])]}
    assert counts['support']==r['context_sizes'][ds]
    path=out/'roles.npz';np.savez_compressed(path,**roles)
    immutable(out/'prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,roles=bind(path),inherited=inp,
        membership_counts=counts,unique_training_points=65536,total_training_memberships=sum(counts['support']),
        complete_reference_coordinate_memberships=sum(counts['reference']),complete_query_coordinate_memberships=sum(counts['query']),
        membership_matches_h11_exact=True,source_truth=inp['source_truth'],elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def qualify_gpu():
    start=time.monotonic();r=registry();rng=np.random.default_rng(30103016);x=rng.normal(size=(512,19)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
    x[2]=x[1];ids=rng.permutation(np.arange(512)*17+3);owners=np.arange(512)%16
    contexts=np.asarray([[min((i-j)%16,(j-i)%16)<=2 for j in range(16)] for i in range(16)])
    root=rng.normal(size=(512,2)).astype(np.float32);records=[]
    for chart in range(16):
        rows=kernel.member_rows(contexts,owners,chart);ix=rows[:33];local=root[rows]*np.float32(1.3)
        nn,dd=fast.nearest(x[ix],x[rows],ids[ix],ids[rows]);oi,od=geometry.nearest(x[ix],x[rows],ids[ix],ids[rows])
        assert np.array_equal(nn,oi) and np.array_equal(dd,od)
        first=kernel.place(x[rows],ids[rows],x[ix],ids[ix],root[rows],local,chart,r['kernel']['a'],r['kernel']['b'])
        for order in (np.arange(32,-1,-1),np.array([0]),np.r_[16:33,0:16,0]):
            value=kernel.place(x[rows],ids[rows],x[ix[order]],ids[ix[order]],root[rows],local,chart,r['kernel']['a'],r['kernel']['b'])
            for key in first:assert np.array_equal(value[key],first[key][order]),key
        assert np.array_equal(first['root_anchor'],geometry.interpolation(root[rows],oi,od))
        records.append(dict(chart=chart,context_rows=len(rows),source_selection_distances_exact=True,reverse_singleton_mixed_duplicate_exact=True))
    immutable(GPUQUAL,dict(status='passed',registration=bind(REG),records=records,scope='Fixed context index/placement assembly on inherited qualified source/arrival kernels; numerical qualification, not research replication.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def graphs(ds):
    start=time.monotonic();r=registry();assert read(GPUQUAL)['status']=='passed';out=directory(ds);pre=read(out/'prepare.json');roles=np.load(checked(pre['roles']))
    source,support,x=atlas.support(ds);old=read(checked(r['inputs'][ds]['overview_prepare']));assert atlas.sha_bytes(x)==old['support_sha256'] and np.array_equal(support.ids,roles['training_ids'])
    contexts=roles['contexts'];owner=roles['training_owner'];sizes=pre['membership_counts']['support'];largest=int(np.argmax(sizes));rows=kernel.member_rows(contexts,owner,largest);times=[]
    for _ in range(2):
        tick=time.monotonic();nn,dd=fast.nearest(x[rows[:256]],x[rows],support.ids[rows[:256]],support.ids[rows]);times.append(time.monotonic()-tick)
        if _:assert np.array_equal(nn,pn) and np.array_equal(dd,pd)
        pn,pd=nn,dd
    forecast=4*times[-1]*sum(sizes)/256+120
    immutable(out/'graph-cost.json',dict(status='admitted' if forecast<1200-(time.monotonic()-start) else 'resource_limited',registration=bind(REG),largest_context=largest,cold_seconds=times[0],warm_seconds=times[1],total_memberships=sum(sizes),forecast_remaining_seconds=forecast,bound_seconds=1200,formula='4*warm256 largest-context search*totalmemberships/256+120',created_utc=now()))
    assert forecast<1200-(time.monotonic()-start)
    arrays={};witnesses=[]
    for chart in range(16):
        rows=kernel.member_rows(contexts,owner,chart);nn,dd=fast.nearest(x[rows],x[rows],support.ids[rows],support.ids[rows])
        witness=geometry.check_search(x[rows],x[rows],support.ids[rows],support.ids[rows],nn,dd,witnesses=2)
        arrays[f'rows_{chart}']=rows;arrays[f'indices_{chart}']=nn;arrays[f'distances_{chart}']=dd
        witnesses.append(dict(chart=chart,rows=len(rows),witness=witness))
        write(out/'graphs-live.json',dict(status='running',completed_contexts=chart+1,updated_utc=now()))
    path=out/'graphs.npz';np.savez_compressed(path,**arrays)
    immutable(out/'graphs.json',dict(status='complete',registration=bind(REG),dataset=ds,graphs=bind(path),preparation=bind(out/'prepare.json'),witnesses=witnesses,
        total_memberships=sum(sizes),directed_edges=15*sum(sizes),source_pca_verified_rows=source.verified_rows,
        scope='Exact source15 within each fixed overlapping context. Existing embeddings/metric only; changed neighbor pool and negative population disclosed, no learned relationships.',elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def fit(ds):
    from threadpoolctl import threadpool_limits
    start=time.monotonic();r=registry();out=directory(ds);g=np.load(checked(read(out/'graphs.json')['graphs']));source,support,x=atlas.support(ds);cells=[]
    assert atlas.sha_bytes(x)==read(checked(r['inputs'][ds]['overview_prepare']))['support_sha256']
    for chart in range(16):
        rows=g[f'rows_{chart}'];folder=out/'fits'/str(chart)
        with threadpool_limits(limits=2):_,receipt=fitting.fit_layout(x[rows],g[f'indices_{chart}'],g[f'distances_{chart}'],folder)
        cells.append(dict(chart=chart,rows=len(rows),receipt=bind(folder/'fit.json')))
        write(out/'fit-live.json',dict(status='running',completed_charts=chart+1,updated_utc=now()))
    immutable(out/'fit.json',dict(status='complete',registration=bind(REG),dataset=ds,cells=cells,graphs=bind(out/'graphs.json'),unique_training_points=65536,
        total_training_memberships=sum(c['rows'] for c in cells),epochs_per_chart=200,negative_selection='Entire context; more memberships are more work, not equal-compute evidence.',
        elapsed_seconds=time.monotonic()-start,source_pca_verified_rows=source.verified_rows,completed_utc=now()));source.close()


def layouts(ds,branch):
    r=registry();out=directory(ds);root=np.load(checked(read(checked(r['inputs'][ds]['global_fit']))['coordinates']))
    local=None
    if branch=='local':local={c['chart']:np.load(checked(read(checked(c['receipt']))['coordinates'])) for c in read(out/'fit.json')['cells']}
    return root,local


def project(ds,branch):
    assert branch in ('controls','local');start=time.monotonic();r=registry();assert read(GPUQUAL)['status']=='passed';out=directory(ds)
    pre=read(out/'prepare.json');roles=np.load(checked(pre['roles']));contexts=roles['contexts'];source,support,x=atlas.support(ds)
    root,local=layouts(ds,branch);before=atlas.sha_bytes(root);before_local={c:atlas.sha_bytes(z) for c,z in (local or {}).items()}
    assert atlas.sha_bytes(x)==read(checked(r['inputs'][ds]['overview_prepare']))['support_sha256']
    q,pos,_=atlas.query_pack(ds,atlas.registry());qx=q['vectors'][pos];qi=np.asarray(roles['query_ids'],np.int64)
    tree=np.load(checked(read(checked(r['inputs'][ds]['overview_prepare']))['router']));support_rows={c:kernel.member_rows(contexts,roles['training_owner'],c) for c in range(16)}
    def insert(chart,v,ids):
        rows=support_rows[chart]
        return kernel.place(x[rows],support.ids[rows],v,ids,root[rows],None if local is None else local[chart],chart,r['kernel']['a'],r['kernel']['b'])
    cal=np.arange(4096,5120);root_times=[]
    for _ in range(2):
        tick=time.monotonic();nn,dd=fast.nearest(qx[cal],x,qi[cal],support.ids);rz=geometry.interpolation(root,nn,dd);root_times.append(time.monotonic()-tick)
        assert np.array_equal(rz,roles['queries_global'][cal])
    observations=[];forecast=4*root_times[-1]*(N+5120)/1024+180
    for chart in range(16):
        selected=cal[contexts[chart,roles['query_owner'][cal]]];assert len(selected)>0;times=[]
        for _ in range(2):
            tick=time.monotonic();value=insert(chart,qx[selected],qi[selected]);times.append(time.monotonic()-tick)
            if _:
                for key in value:assert np.array_equal(value[key],previous[key]),key
            previous=value
        count=pre['membership_counts']['reference'][chart]+pre['membership_counts']['query'][chart]
        forecast+=4*times[-1]*count/len(selected)
        observations.append(dict(chart=chart,calibration_memberships=len(selected),total_arrival_memberships=count,cold_seconds=times[0],warm_seconds=times[1]))
    bound=900 if branch=='controls' else 1200
    immutable(out/(branch+'-projection-cost.json'),dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',registration=bind(REG),root_timings=root_times,context_timings=observations,
        forecast_remaining_seconds=forecast,bound_seconds=bound,formula='4*warm root1024 extrapolation + sum4*eachcontextwarm/calcount*allmemberships +180. All required contexts counted.',created_utc=now()))
    assert forecast<bound-(time.monotonic()-start)
    reference=source.role('reference_clean',N);assert np.array_equal(reference.ids,roles['reference_ids']);tick=time.monotonic();rx=reference.materialize();read_s=time.monotonic()-tick
    arrays={};stats={};costs={}
    for name,v,ids,owners in [('queries',qx,qi,roles['query_owner']),('reference',rx,reference.ids,roles['reference_owner'])]:
        tick=time.monotonic();nn,dd=fast.nearest(v,x,ids,support.ids);rz=geometry.interpolation(root,nn,dd)
        assert np.array_equal(rz,roles[name+'_global']) and np.array_equal(spatial.route(rz,tree,4)-16,owners)
        costs[name+'_root_seconds']=time.monotonic()-tick
        for chart in range(16):
            ix=kernel.member_rows(contexts,owners,chart);tick=time.monotonic();value=insert(chart,v[ix],ids[ix]);costs[name+f'_context_{chart}_seconds']=time.monotonic()-tick
            arrays[('qpos_' if name=='queries' else 'rpos_')+str(chart)]=ix
            keep=('root_anchor',) if branch=='controls' else ('bary','attraction')
            for key in keep:arrays[name+'_'+key+'_'+str(chart)]=value[key]
            if branch=='local':
                stats[name+'_'+str(chart)]=arrival.statistics(value['stats'])
                if name=='queries':arrays['query_stats_'+str(chart)]=value['stats']
            if name=='queries':
                for order in (np.arange(min(32,len(ix))-1,-1,-1),np.array([0]),np.r_[16:32,0:16,0]):
                    witness=insert(chart,np.ascontiguousarray(v[ix[order]]),np.ascontiguousarray(ids[ix[order]]))
                    for key in value:assert np.array_equal(witness[key],value[key][order]),key
            write(out/(branch+'-projection-live.json'),dict(status='running',role=name,completed_contexts=chart+1,updated_utc=now()))
    assert before==atlas.sha_bytes(root) and before_local=={c:atlas.sha_bytes(z) for c,z in (local or {}).items()}
    path=out/(branch+'-projection.npz');np.savez_compressed(path,**arrays)
    with np.load(path) as reloaded:
        for key in arrays:assert np.array_equal(arrays[key],reloaded[key]),key
    immutable(out/(branch+'-projection.json'),dict(status='complete',registration=bind(REG),dataset=ds,branch=branch,arrays=bind(path),preparation=bind(out/'prepare.json'),
        all_original_root_coordinates_and_owners_exact=True,all_required_context_memberships_emitted=True,singleton_reverse_mixed_duplicate_saved_reload_exact=True,
        frozen_training_geometry=True,full_path_placement_seconds=costs,reference_loading_seconds=read_s,optimizer_statistics=stats,source_pca_verified_rows=source.verified_rows,
        scope='Each point has persistent coordinates in every fixed context containing its owner. Source search repeated/charged for independent controls/local branches. Coordinates of other points are never used for placement.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def dispatch(action,*args):
    from . import overlap_context_evaluate as evaluate
    getattr(evaluate,action)(*args)


def register():
    from . import overlap_context_evaluate as evaluation,overlap_context_performance as performance
    from .scheduler_v3 import admission_lock,campaign_disk_used
    from .operational import contract
    assert not REG.exists();inputs={};sizes={};old=h15.registry()
    for ds,inp in old['inputs'].items():
        parent=overview.directory(ds);frames=read(checked(inp['frame_preparation']));roster=np.load(checked(frames['roster']));contexts=h11.hop_distances(roster['edges'])<=1
        owner=np.load(checked(read(parent/'prepare.json')['router']))['training_owner'];sizes[ds]=[len(kernel.member_rows(contexts,owner,c)) for c in range(16)]
        inputs[ds]=dict(overview_prepare=bind(parent/'prepare.json'),overview_projection=bind(parent/'projection.json'),global_fit=bind(parent/'global-fit.json'),
            frame_preparation=inp['frame_preparation'],coverage=inp['coverage'],source_truth=inp['source_truth'],aligned_projection=inp['projections']['aligned'],
            aligned_union_profile=bind(h15.directory(ds)/'aligned_adjacent_union.json'),old_owner_profiles=inp['baselines'],
            predecessor_contrasts=bind(h15.directory(ds)/'contrasts.json'),gain_loss=bind(ROOT/'hierarchy'/ds/'overlap-gain-loss-v1/complete.json'))
    parents=[h15.REG,ROOT/'registrations/hierarchy-overview-detail-dimension-v1.json',fast.REG]
    paths=[__file__,kernel.__file__,evaluation.__file__,performance.__file__]
    for p in parents:paths += [v['path'] for v in read(p)['sources']]
    paths=list(dict.fromkeys(map(str,paths)));jobs=[]
    def need(path,status='complete'):return dict(path=str(path),**({} if status is None else dict(status=status)))
    def draft(action,ds='shared',args=(),seconds=180,threads=2,memory=8,disk=.002,gpu=False,fit=False,outputs=(),deps=()):
        jid='46-overlap-context-'+action+'-'+ds+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=jid,action=action,dataset=ds,args=list(args),seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=fit,outputs=list(map(str,outputs)),dependencies=list(deps)))
        return ROOT/'jobs'/jid/'receipt.json'
    draft('qualify',seconds=180,memory=2,outputs=[QUAL])
    draft('qualify_gpu',seconds=180,threads=4,memory=4,gpu=True,outputs=[GPUQUAL],deps=[need(QUAL,'passed')])
    for ds in inputs:
        out=directory(ds);draft('prepare',ds,seconds=120,disk=.008,outputs=[out/'prepare.json'],deps=[need(QUAL,'passed')])
        draft('graphs',ds,seconds=1200,threads=4,memory=12,disk=.05,gpu=True,outputs=[out/'graphs.json'],deps=[need(out/'prepare.json'),need(GPUQUAL,'passed')])
        fit_receipt=draft('fit',ds,seconds=900,memory=12,disk=.015,fit=True,outputs=[out/'fit.json'],deps=[need(out/'graphs.json')])
        control_receipt=draft('project',ds,['controls'],seconds=900,threads=4,memory=12,disk=.025,gpu=True,outputs=[out/'controls-projection.json'],deps=[need(out/'prepare.json'),need(GPUQUAL,'passed')])
        # A failed fit is a terminal local-geometry limitation. The control
        # projection and root score have no dependency on this fit.
        local_receipt=draft('project_local_attempt',ds,seconds=1200,threads=4,memory=14,disk=.045,gpu=True,outputs=[out/'local-projection-attempt.json'],deps=[need(fit_receipt,None),need(GPUQUAL,'passed')])
        attempts=[]
        for model in MODELS:
            deps=[need(out/'prepare.json')]
            if model=='root_anchor':deps.append(need(control_receipt,None))
            if model in ('bary','attraction'):deps.append(need(local_receipt,None))
            attempts.append(draft('score',ds,[model],seconds=900,memory=10,disk=.005,outputs=[out/(model+'-attempt.json')],deps=deps))
        draft('movement',ds,seconds=180,memory=6,disk=.004,outputs=[out/'movement.json'],deps=[need(local_receipt,None)])
        draft('performance',ds,seconds=600,threads=4,memory=12,disk=.003,gpu=True,outputs=[out/'performance.json'],deps=[need(control_receipt,None),need(local_receipt,None)])
        draft('compare',ds,seconds=240,memory=6,disk=.003,outputs=[out/'contrasts.json'],deps=[need(p,None) for p in attempts])
    qualifications=dict(source_selection=bind(fast.QUAL),arrival=bind(ROOT/'reports/hierarchy-anchor-dimension-qualification-v1.json'),
        native_fit=bind(ROOT/'reports/hierarchy-atlas-fit-qualification-v1.json'),union_rank=bind(h15.QUAL))
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[]
        for p in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(p)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
        peak=actual+sum(j['disk_gib'] for j in pending)+sum(j['disk'] for j in jobs)+.02+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60
        assert shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        # Entire H16 serialized after all old non-score work; only the known
        # independent H14 score phase gets four resource-feasible CPU workers.
        scores=[j for j in pending if j['id'].startswith('42-window4m-score-')]
        assert all(j['threads']==2 and not j['gpu'] and j['memory_gib']==12 for j in scores)
        schedule=sum(j['seconds']+20 for j in [*jobs,*[j for j in pending if j not in scores]])+math.ceil(len(scores)/4)*1820
        start=datetime.now(timezone.utc).timestamp();c=contract()
        assert start+schedule<datetime.fromisoformat(c['new_work_cutoff_utc']).timestamp()
        # Even the complete serialized workload is forecast before fit cutoff;
        # the controller also enforces each fit's hour32 limit at launch.
        assert start+schedule<datetime.fromisoformat(c['new_fit_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),parents=[bind(p) for p in parents],sources=[bind(p) for p in paths],inputs=inputs,context_sizes=sizes,qualifications=qualifications,
            kernel=read(arrival.REG)['kernel'],model_order=list(MODELS),
            hypothesis='H15 newly visible source targets stay far down the tested shared-frame ranking. Jointly fitting fixed overlapping training contexts may bring those targets into useful budgets, at a cost in chart density, memberships, fitting, movement or serving.',
            contract='Immutable2Doverview/16ownerwindows. Context=owner plus all one-hop adjacent regions from training-only overview rectangles. Persistent coordinate function per chart; each point emits all contexts containing its owner. No query-dependent refit, source-target selector or high-dimensional reranking. This is a multi-chart contract, distinct from one global coordinate.',
            identifiability='Root coordinates with same union; root geometry via context anchors; native2Dcontext barycenter; samegeometry fixed32stepattraction. Same full targets/visibility/IDs. Old shared-frame union is a system comparison, not an isolated geometry effect. Independent charts do not establish learned-scale sharing or consistency-supervision gains.',
            graph_fit='Same65536unique training points, about336k memberships per dataset; exactFP32source15 within eachcontext, pinnedUMAP0.6.0/200epochs/random42/full-contextnegativepool. Charge changed graph/negative population and memberships; not equalcompute. Existingembeddings only; no newlearnedrelationships/GraphMAE.',
            roles='Bothdatasets262144cleanrefs,4096exposedH15developmentqueries,1024existingcalibrationqueries. Originalfamily exclusions and source preprocessing. No newfit/drawreplication,confirmation/reserve,dataset or embeddings.',
            validity='CPUindependent dense/tie/self-exclusion/reorder rank assembly qualification; GPUcontext selection/placement qualification; each real source graphFP64witness; everyoldroot coordinate/owner exact; completeper-chart membership, singleton/reverse/mixed/duplicate/savedreload, frozengeometry. Failedfit/localprojection doesnotblockroot/expandedanchorcontrols.',
            evaluation='Sixbudgets,conditional2000family intervals,zero/tails/coverage/inverseunreachable/sourceexcess/collisiondensity,source/overviewboundary andownercohorts. Training-only alignment andsamepointdisagreement/versionmovement, notcontinuousseamquality. Fullall-contextinsertion with cold/warm1/32/256/1024calibrationrequests; payloadandCPU/GPU/sourcecosts. Encoder,indexlookup/render/network excluded.',
            gates=read(h15.REG)['gates'],promotion='Not assessed',
            stopping='Oneboundedattemptpercell; graphs1200s,fit900s,controlprojection900s,local1200s,score900s,performance600s. Calibration4x forecasts before production. No unchangedretry,rostershrinking,sweep orboundincrease; failedcomparisons unresolved. Newhypothesis/execution requires newidentity.',
            forecasts=dict(**bounds,new_stage_disk_reservations_gib=sum(j['disk'] for j in jobs),new_retained_gib_bound=sum(j['disk'] for j in jobs)+.02,
                actual_storage_gib=actual,prospective_storage_with_all_reservations_and_closeout_gib=peak,
                complete_serial_h16_plus_old_non_score_and_four_h14_score_worker_waves_seconds=schedule,
                scope='Full unfinished bounds and physical bytes; no materialized-storage credit. Actual runtime resource/deadline guards remain authoritative; shared-host contention can leave cells unresolved.'),stages=jobs))
        for d in jobs:
            action=d['action'];args=[] if d['dataset']=='shared' else [d['dataset'],*d['args']]
            module=MODULE+'.overlap_context';argv=[action,*args]
            if action in ('qualify','score','movement','compare'):argv=['dispatch','score_attempt' if action=='score' else action,*args]
            if action=='performance':module=MODULE+'.overlap_context_performance';argv=['run',d['dataset']]
            j=spec(d['id'],module,argv,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=d['fit'],outputs=d['outputs'],card='U8',experiment=EXPERIMENT,registration=REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']=38
            if d['gpu']:j['env']={'CUBLAS_WORKSPACE_CONFIG':':4096:8','NVIDIA_TF32_OVERRIDE':'0'}
            enqueue(j,[need(ENROLLED),*d['dependencies']])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[j['id'] for j in jobs],forecast=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


def project_local_attempt(ds):
    r=registry();out=directory(ds)
    if (out/'fit.json').exists():
        project(ds,'local');result=dict(scientific_status='complete',projection=bind(out/'local-projection.json'))
    else:
        receipt=ROOT/'jobs'/f'46-overlap-context-fit-{ds}'/'receipt.json';assert receipt.exists()
        result=dict(scientific_status='unresolved',reason='Local fit attempt has no complete geometry; overview and expanded anchors are independent.',fit_attempt=bind(receipt))
    immutable(out/'local-projection-attempt.json',dict(status='complete',registration=bind(REG),dataset=ds,**result,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
