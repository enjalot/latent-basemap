"""H15: achieved ranking in fixed shared-frame window unions."""
from .common import *
from . import frame_translation as frames,overlap_coverage as ceiling,hierarchy_overview_charts as overview
from . import window_population_partition_score_v2 as exact,capacity_dimension
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features,summary
from .window_population_evaluate import feature_names
from .jobs import spec,enqueue
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import truth,metrics
import numpy as np
import sys,time

REG=ROOT/'registrations/hierarchy-overlap-ranking-v1.json'
QUAL=ROOT/'reports/hierarchy-overlap-ranking-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-overlap-ranking-enrollment-v1.json'
EXPERIMENT='UC-B2-H15-fixed-overlap-ranking-v1'
FRAMES=('aligned','guarded')
POLICIES=('nearest_adjacent','adjacent_union')
N=262144


def directory(ds):return ROOT/'hierarchy'/ds/'overlap-ranking-v1'
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def selections(z,owner,edges,segments,hops):
    owner=np.asarray(owner,np.int64);near=np.zeros((len(owner),16),bool);near[np.arange(len(owner)),owner]=True
    adjacent,_,_=ceiling.geometry.nearest_adjacent(z,owner,edges,segments)
    near[np.arange(len(owner)),adjacent]=True
    return dict(nearest_adjacent=near,adjacent_union=hops[owner]<=1)


def union_score(qm,rm,qi,ri,tr,masks,ro):
    """Group identical unions; reuse the qualified exact masked-rank kernel."""
    masks=np.asarray(masks,bool);ro=np.asarray(ro);qi=np.asarray(qi,np.int64);result={};filled=np.zeros(len(qi),bool)
    unions,labels=np.unique(masks,axis=0,return_inverse=True)
    for label,mask in enumerate(unions):
        ix=np.flatnonzero(labels==label);sub=canonical_subtruth(tr,ix,qi[ix])
        # Synthetic owner0 means this exact union; owner1 is excluded.
        value=exact.partitioned_score(qm[ix],rm,qi[ix],ri,sub,np.zeros(len(ix),np.uint8),(~mask[ro]).astype(np.uint8),True)
        flat=np.concatenate([np.arange(tr['offsets'][i],tr['offsets'][i+1]) for i in ix])
        for key,arr in value.items():
            if not isinstance(arr,np.ndarray):
                if key not in result:result[key]=arr
            elif key=='truth_offsets':result[key]=np.asarray(tr['offsets']).copy()
            elif key in exact.GLOBAL_ARRAYS:
                if key in result:assert np.array_equal(result[key],arr),key
                else:result[key]=arr.copy()
            elif key in profiles.FLAT:
                if key not in result:result[key]=np.empty((len(tr['ids']),*arr.shape[1:]),arr.dtype)
                result[key][flat]=arr
            else:
                assert arr.ndim and len(arr)==len(ix),(key,arr.shape)
                if key not in result:result[key]=np.empty((len(qi),*arr.shape[1:]),arr.dtype)
                result[key][ix]=arr
        assert not filled[ix].any();filled[ix]=True
    assert filled.all()
    for key in ('ids','weights'):assert np.array_equal(result['truth_'+key],tr[key]),key
    assert np.allclose(result['excluded_mass'][:,None]+result['eligible_but_missed']+result['recall'],1,atol=1e-12,rtol=0)
    result['map_rank_backend']='qualified exact per-mask tree, grouped identical fixed window unions'
    return result


def qualify():
    start=time.monotonic();r=registry()
    for b in r['qualifications'].values():assert read(checked(b))['status']=='passed'
    rng=np.random.default_rng(30103015);checks=[]
    for dim in (2,3):
        for kind in ('random','duplicates','all_tied'):
            x=rng.normal(size=(512,19)).astype(np.float32);ids=(np.arange(512)*17+9).astype(np.int64);qi=ids[:32]
            rm=rng.normal(size=(512,dim)).astype(np.float32);qm=rm[:32].copy();ro=np.arange(512)%16
            if kind=='duplicates':rm[:64]=0;qm[:16]=0
            if kind=='all_tied':rm[:]=0;qm[:]=0
            tr=truth.build_truth(x[:32],x,qi,ids,'cosine');masks=np.zeros((32,16),bool)
            for row in range(32):masks[row,rng.choice(16,1+row%5,replace=False)]=True
            got=union_score(qm,rm,qi,ids,tr,masks,ro);zero=0
            for row in range(32):
                use=canonical_subtruth(tr,np.array([row]),qi[row:row+1]);mask=masks[row,ro]
                dense=metrics.score_exact(qm[row:row+1],rm,qi[row:row+1],ids,use,scaled_fractions=(.0001,.001,.01),eligible_ref_mask=mask)
                single=profiles.subset(got,[row]);zero+=int(single['coverage'][0]==0)
                for key,arr in dense.items():
                    if isinstance(arr,np.ndarray) and not key.startswith('map_top15_'):
                        assert np.array_equal(single[key],arr,equal_nan=True) if arr.dtype.kind in 'fc' else np.array_equal(single[key],arr),key
                eligible=np.flatnonzero(mask & (ids!=qi[row]));distance=np.zeros(len(eligible),np.float64)
                for axis in range(dim):
                    d=rm[eligible,axis].astype(np.float64)-np.float64(qm[row,axis]);distance+=d*d
                order=np.lexsort((ids[eligible],distance))[:15]
                assert np.array_equal(single['map_top15_reference_positions'][0],eligible[order])
                assert np.array_equal(single['map_top15_distance_squared'][0],distance[order])
            ix=np.r_[31:0:-1,0,7,7];sub=canonical_subtruth(tr,ix,qi[ix]);reorder=union_score(qm[ix],rm,qi[ix],ids,sub,masks[ix],ro)
            exact.identical_arrays(profiles.subset(got,ix),reorder)
            checks.append(dict(dimension=dim,kind=kind,queries=32,zero_coverage_queries=zero,dense_all_other_arrays_exact=True,independent_top15_all_rows_exact=True,reordered_duplicate_exact=True))
    immutable(QUAL,dict(status='passed',registration=bind(REG),synthetic=checks,
        scope='Grouping/assembly qualification on existing exact masked-rank kernels. Dense legacy top15 is replaced by an independent eligible full-sort distance/stable-ID oracle on every row. No source-quality or fit replication.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def prepare(ds):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';inp=r['inputs'][ds];out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    base=np.load(checked(read(checked(inp['overview_projection']))['arrays']));cp=np.load(checked(read(checked(inp['coverage']))['per_query']))
    fp=read(checked(inp['frame_preparation']));roster=np.load(checked(fp['roster']));edges,segments=roster['edges'],roster['segments'];hops=ceiling.hop_distances(edges)
    assert np.array_equal(edges,cp['edges']) and np.array_equal(segments,cp['segments'])
    masks=selections(base['queries_global'],base['query_owner'],edges,segments,hops)
    for policy in POLICIES:
        assert np.array_equal(masks[policy][:4096],cp['selections'][:,ceiling.POLICIES.index(policy)])
        for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
            assert np.array_equal(masks[policy][ix],selections(base['queries_global'][ix],base['query_owner'][ix],edges,segments,hops)[policy])
    arrays=dict(query_ids=base['query_ids'],query_positions=base['query_positions'],query_families=base['query_families'],
        reference_ids=base['reference_ids'],query_owner=base['query_owner'],reference_owner=base['reference_owner'],
        boundary=base['overview_query_boundary_margin']<.1,original_source_boundary=base['query_boundary_margin']<.1,**masks)
    for frame in FRAMES:
        v=np.load(checked(read(checked(inp['projections'][frame]))['arrays']))
        for key in ('query_ids','query_positions','query_families','reference_ids','query_owner','reference_owner'):assert np.array_equal(arrays[key],v[key]),key
        for role in ('queries','reference'):arrays[role+'_'+frame]=v[role+'_'+frame]
    path=out/'projection-and-unions.npz';np.savez_compressed(path,**arrays)
    records={}
    for frame in FRAMES:
        for policy in ('owner','all'):
            binding=inp['baselines'][frame][policy];record=read(checked(binding));a=np.load(checked(record['per_query']))
            assert np.array_equal(a['query_ids'],arrays['query_ids'][:4096]) and np.array_equal(a['query_families'],arrays['query_families'][:4096])
            assert np.array_equal(a['query_owner'],arrays['query_owner'][:4096]) and np.array_equal(a['boundary'],arrays['boundary'][:4096])
            records[frame+'_'+policy]=binding
    immutable(out/'prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,arrays=bind(path),baselines=records,
        source_truth=inp['source_truth'],coverage=inp['coverage'],coordinates_owners_ids_families_exact=True,geometric_membership_equals_h11_exact=True,
        independent_arrival_membership_parity=True,inherited_movement=inp['movement'],inherited_performance=inp['performance'],
        scope='Copy unchanged coordinates into a bounded reviewable union payload. No new fit, placement, frame transform, source graph, query optimizer or truth construction.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def score(ds,frame,policy):
    start=time.monotonic();r=registry();assert frame in FRAMES and policy in POLICIES;out=directory(ds);pre=read(out/'prepare.json');a=np.load(checked(pre['arrays']))
    qi=np.asarray(a['query_ids'],np.int64);ri=np.asarray(a['reference_ids'],np.int64);assert len(ri)==N
    tr=observed_training.load_truth(checked(pre['source_truth']).parent)
    assert truth.array_sha256(qi)==tr['query_ids_sha256'] and truth.array_sha256(ri)==tr['reference_ids_sha256']
    qm,rm=a['queries_'+frame],a['reference_'+frame];ro=a['reference_owner'];masks=a[policy];pilot=np.arange(4096,4352);positions=np.arange(4096)
    tick=time.monotonic();union_score(qm[pilot],rm,qi[pilot],ri,canonical_subtruth(tr,pilot,qi[pilot]),masks[pilot],ro);pilot_s=time.monotonic()-tick
    forecast=4*pilot_s*16+60;tag=frame+'_'+policy;bound=600
    immutable(out/(tag+'-cost.json'),dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',registration=bind(REG),calibration_rows=256,pilot_seconds=pilot_s,forecast_remaining_seconds=forecast,bound_seconds=bound,formula='4*cal256*4096/256+60',created_utc=now()))
    assert forecast<bound-(time.monotonic()-start)
    use=canonical_subtruth(tr,positions,qi[positions]);tick=time.monotonic();value=union_score(qm[positions],rm,qi[positions],ri,use,masks[positions],ro);rank_s=time.monotonic()-tick
    ceiling_record=read(checked(pre['coverage']));cv=np.load(checked(ceiling_record['per_query']));column=ceiling.POLICIES.index(policy)
    assert np.max(np.abs(value['coverage']-cv['coverage'][:,column]))<1e-12
    assert np.array_equal(value['eligible_reference_count'],cv['candidate_rows'][:,column])
    source=sources.Source(ds);role=source.role('reference_clean',N);assert np.array_equal(role.ids,ri)
    q,pos,_=overview.atlas.query_pack(ds,overview.PARENT_REGISTRY());qx=q['vectors'][pos[:4096]]
    top=value['map_top15_reference_positions'];assert (top>=0).all();unique,inv=np.unique(top,return_inverse=True);x=role[unique];lookup=inv.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(4096):excess[i]=np.maximum(truth.source_distances(qx[i],x[lookup[i]],'cosine').astype(np.float64)-float(use['cutoff'][i]),0)
    value.update(query_ids=qi[:4096],query_families=a['query_families'][:4096],query_owner=a['query_owner'][:4096],boundary=a['boundary'][:4096],
        original_source_boundary=a['original_source_boundary'][:4096],top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(value))
    cohorts=dict(all=positions,overview_boundary=np.flatnonzero(value['boundary']),overview_interior=np.flatnonzero(~value['boundary']),
        original_source_boundary=np.flatnonzero(value['original_source_boundary']),original_source_interior=np.flatnonzero(~value['original_source_boundary']))
    groups={}
    for name,ix in cohorts.items():
        if len(ix)<30:continue
        g=summary(profiles.subset(value,ix));g['overview_window_cohorts']=g.pop('source_window_cohorts');groups[name]=g
    density=[]
    unions,labels=np.unique(masks[:4096],axis=0,return_inverse=True)
    for label,mask in enumerate(unions):
        z=np.asarray(rm[mask[ro]],np.float64);_,counts=np.unique(z,axis=0,return_counts=True)
        density.append(dict(windows=np.flatnonzero(mask).tolist(),queries=int((labels==label).sum()),rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    path=out/(tag+'.npz');np.savez_compressed(path,**{k:v for k,v in value.items() if isinstance(v,np.ndarray)})
    immutable(out/(tag+'.json'),dict(status='complete',registration=bind(REG),dataset=ds,frame=frame,policy=policy,population='262144',queries=4096,references=N,
        preparation=bind(out/'prepare.json'),per_query=bind(path),truth_manifest=pre['source_truth'],groups=groups,density=density,rank_seconds=rank_s,
        coverage_agrees_with_h11_within_1e_minus_12=True,coverage_max_abs_discrepancy=float(np.max(np.abs(value['coverage']-cv['coverage'][:,column]))),candidate_counts_agree_exact=True,source_pca_verified_rows=source.verified_rows,
        validity='Unchanged persistent shared-frame coordinates; exact grouped masked ranks and complete source-target mass. Geometric visibility exactly matches H11 without target-informed selection.',
        mechanism='Membership and fixed frame offsets are separate factors. Added candidates can bring targets and competing distractors; no coordinate refit or cross-frame raw-distance comparison.',
        utility='Quality, full tails, coverage, candidate payload, source-distance excess and union density. Frame movement and complete point insertion are inherited; multiwindow lookup/render/network latency is not measured.',
        uncertainty='Conditional2000family intervals on4096exposed queries and fixed frames; not fit/draw variability or simultaneous inference.',promotion='Not assessed',elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def compare(ds):
    r=registry();out=directory(ds);pre=read(out/'prepare.json');bindings=dict(pre['baselines']);data={};missing=[];comparisons=[]
    for frame in FRAMES:
        for policy in POLICIES:
            p=out/(frame+'_'+policy+'.json')
            if p.exists():bindings[frame+'_'+policy]=bind(p)
    for name,b in bindings.items():data[name]=dict(np.load(checked(read(checked(b))['per_query'])))
    contrasts=[]
    for frame in FRAMES:
        for policy in POLICIES:
            contrasts.append((frame+'_'+policy+'_vs_owner',{frame+'_owner':-1,frame+'_'+policy:1}))
            contrasts.append((frame+'_'+policy+'_vs_all',{frame+'_all':-1,frame+'_'+policy:1}))
        contrasts.append((frame+'_union_vs_nearest',{frame+'_nearest_adjacent':-1,frame+'_adjacent_union':1}))
    for policy in ('owner',*POLICIES,'all'):contrasts.append(('frame_'+policy,{'aligned_'+policy:-1,'guarded_'+policy:1}))
    for policy in POLICIES:contrasts.append(('frame_membership_interaction_'+policy,{'aligned_owner':1,'aligned_'+policy:-1,'guarded_owner':-1,'guarded_'+policy:1}))
    for name,coefs in contrasts:
        absent=[model for model in coefs if model not in data]
        if absent:missing.append(dict(name=name,missing_models=absent));continue
        base=data[next(iter(coefs))]
        for model in coefs:
            for key in ('query_ids','query_families','query_owner','boundary','truth_offsets','truth_ids','truth_weights','budget_labels'):assert np.array_equal(base[key],data[model][key]),key
        if name.startswith('frame_') and not name.startswith('frame_membership_'):
            for model in coefs:
                for key in ('coverage','eligible_reference_count'):assert np.array_equal(base[key],data[model][key]),key
        delta=sum(c*features(data[model]) for model,c in coefs.items());families=base['query_families']
        cohorts=dict(all=np.arange(len(families)),overview_boundary=np.flatnonzero(base['boundary']),overview_interior=np.flatnonzero(~base['boundary']))
        cohorts.update({f'overview_window_{label}':np.flatnonzero(base['query_owner']==label) for label in range(16)})
        groups={label:profiles.mean_intervals(delta[ix],families[ix]) for label,ix in cohorts.items() if len(ix)>=30};ci=np.asarray(groups['all']['ci95_percentile'])
        comparisons.append(dict(name=name,coefficients=coefs,groups=groups,useful_frontier=None if name.startswith('frame_membership_') else dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))))
    immutable(out/'contrasts.json',dict(status='complete',registration=bind(REG),dataset=ds,inputs=bindings,comparisons=comparisons,unavailable=missing,
        scientific_status='partial' if missing else 'complete',feature_names=feature_names(data['aligned_owner']),
        scope='Two persistent shared-frame map versions and two target-independent visibility policies. Matched source/family/coordinate identities; coverage equality only for frame effects at identical visibility. Interaction margins are explanatory, not promotion.',completed_utc=now()))


def register():
    from .scheduler_v3 import admission_lock,campaign_disk_used
    from .operational import contract
    import shutil
    assert not REG.exists()
    # This small independent CPU study fits without retiring the active full
    # coordinates; admission counts those actual bytes and all live reservations.
    storage=ROOT/'registrations/operations-completed-wide-density-cache-retirement-v1.json'
    inputs={};freg=frames.registry();creg=ceiling.registry()
    for ds in ('openalex','monet'):
        fp=frames.directory(ds);old=read(fp/'prepare.json')['inherited']
        inputs[ds]=dict(overview_projection=old['projection'],frame_preparation=bind(fp/'prepare.json'),
            projections=dict(aligned=old['taper_projection'],guarded=bind(fp/'projection.json')),
            coverage=bind(ceiling.directory(ds)/'262144.json'),source_truth=creg['inputs'][ds]['truth']['262144'],
            baselines=dict(aligned=dict(owner=freg['inputs'][ds]['baselines']['262144']['aligned_window'],all=freg['inputs'][ds]['baselines']['262144']['aligned_all']),
                guarded=dict(owner=bind(fp/'262144-guarded_window.json'),all=bind(fp/'262144-guarded_all.json'))),
            movement=bind(fp/'movement.json'),performance=bind(fp/'performance.json'))
    parents=[frames.REG,ceiling.REG,exact.REG];paths=[__file__]
    for p in parents:paths += [b['path'] for b in read(p)['sources']]
    paths=list(dict.fromkeys(map(str,paths)));jobs=[]
    def need(path,status='complete'):return dict(path=str(path),**({} if status is None else dict(status=status)))
    def draft(action,ds='shared',args=(),seconds=180,disk=.004,outputs=(),deps=()):
        jid='43-overlap-ranking-'+action+'-'+ds+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=jid,action=action,dataset=ds,args=list(args),seconds=seconds,threads=2,gpu=False,memory=8,disk=disk,outputs=list(map(str,outputs)),dependencies=list(deps)))
        return ROOT/'jobs'/jid/'receipt.json'
    draft('qualify',seconds=120,disk=.002,outputs=[QUAL])
    for ds in inputs:
        out=directory(ds);draft('prepare',ds,seconds=180,disk=.012,outputs=[out/'prepare.json'],deps=[need(QUAL,'passed')]);attempts=[]
        for frame in FRAMES:
            for policy in POLICIES:attempts.append(draft('score',ds,[frame,policy],seconds=600,outputs=[out/(frame+'_'+policy+'.json')],deps=[need(out/'prepare.json')]))
        draft('compare',ds,seconds=240,outputs=[out/'contrasts.json'],deps=[*[need(p,None) for p in attempts],need(out/'prepare.json')])
    with admission_lock(ROOT):
        forecast=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[]
        for p in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(p)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
        peak=actual+sum(j['disk_gib'] for j in pending)+sum(j['disk'] for j in jobs)+.02+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60
        assert shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        all_stages=[*pending,*jobs];serial=sum(j['seconds']+20 for j in all_stages)
        # A prospective whole-roster schedule: all non-score work is serial,
        # with dependency ordering before/after a middle score phase. Only
        # explicitly recognized2thread score stages use four concurrent slots.
        score_jobs=[j for j in all_stages if j['id'].startswith(('42-window4m-score-','43-overlap-ranking-score-'))]
        assert all(j['threads']==2 and not j['gpu'] and j.get('memory_gib',j.get('memory'))<=12 for j in score_jobs)
        import math
        other_seconds=sum(j['seconds']+20 for j in all_stages if j not in score_jobs)
        wave_seconds=math.ceil(len(score_jobs)/4)*max([j['seconds']+20 for j in score_jobs],default=0)
        schedule_seconds=other_seconds+wave_seconds
        assert datetime.now(timezone.utc).timestamp()+schedule_seconds<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),parents=[bind(p) for p in parents],sources=[bind(p) for p in paths],inputs=inputs,qualifications=dict(masked_ranks=bind(exact.QUAL),geometric_membership=bind(ceiling.QUAL)),pending_storage_action=bind(storage),
            hypothesis='Adjacent windows expose more target mass, but extra shared-frame competitors may prevent useful achieved recovery. Fixed overview-guarded offsets may change this conversion of coverage into ranking.',
            map_contract='Every point has a fixed owner and one persistent shared-frame coordinate per named map version. Visibility is owner+nearest geometric adjacent window or owner+allone-hopadjacentwindows. No query-conditioned coordinate transforms, source-target selector, high-dimensional reranking or refitting.',
            controls='Originalaligned and overview-guarded translated frames; unchangedowner/allwindowprofiles, both datasets. Membership effects withinframe; frameeffects atfixedmembership; frame×membershipinteraction. Free translations remain a tested full-frame negative tradeoff, omitted from this bounded fixed-guard mechanism question,not familyrejection.',
            roles='Exactly4096existing H10/H11developmentqueries and1024existingcalibrationqueries;current262144cleanreferencepopulation only. No newfit/drawreplication,confirmation,reserve,sourcegraph,embedding or dataset.',
            qualification_contract='Groupedunion exactscoring via unchangedqualified maskedtree, independentdenseallotherarrays/top15fullsort on2D/3Dduplicates/ties/zero-coverage/self-exclusion, reorder/duplicate assembly. Realpolicy masks reproduceH11exactly; coverage within1e-12 andcandidatecountsexact.',
            evaluation='Allsixbudgets,conditional2000familyintervals,tails/zero,coverage/unreachable/inversebudget,sourceexcess,uniondensity,overview/sourceboundaryandwindowcohorts. Fullsource-target denominator retained. H10movement/completepointinsertion inherited; addedcandidatecountisapayloaddiagnostic,notmultiwindowlatency.',
            gates=read(frames.REG)['gates'],promotion='Not assessed',
            stopping='Oneattemptpercell; cal256forecast4*elapsed*4096/256+60mustfit600seconds. Noautomaticretry,retunedgates,shrunkrole or longerbounds. Terminalfailedscores permitpartialcomparisons; missingcells remainunresolved. No4Mextension authorized.',
            forecasts=dict(**forecast,new_storage_gib_bound=.09,actual_storage_gib=actual,all_other_disk_reservations_gib=sum(j['disk_gib'] for j in pending),new_stage_disk_reservations_gib=sum(j['disk'] for j in jobs),prospective_storage_with_all_reservations_and_closeout_gib=peak,all_older_and_new_stages_serial_seconds=serial,deadline_forecast=dict(all_non_score_stages_serial_seconds=other_seconds,score_waves_four_workers_seconds=wave_seconds,total_seconds=schedule_seconds,score_concurrency=4,score_aggregate_accounted_cpu_threads=12,score_aggregate_reserved_memory_gib=48,scope='All enrolled non-score stages serial; only recognized2thread score stages overlap in four slots. Dependency order preserved around the score phase. Actual resource/deadline guards remain; external contention can leave work unresolved.')),stages=jobs))
        for d in jobs:
            args=[] if d['dataset']=='shared' else [d['dataset'],*d['args']]
            j=spec(d['id'],MODULE+'.overlap_ranking',[d['action'],*args],threads=2,memory=d['memory'],seconds=d['seconds'],disk=d['disk'],outputs=d['outputs'],card='U7',experiment=EXPERIMENT,registration=REG,sources=paths)
            j['research_phase']='larger_followup';enqueue(j,[need(ENROLLED),*d['dependencies']])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[j['id'] for j in jobs],forecast=forecast,created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
