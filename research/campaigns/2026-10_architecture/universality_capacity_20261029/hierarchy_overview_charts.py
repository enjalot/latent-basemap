"""Refit reusable 2D charts under the frozen learned-overview partition."""
from .common import *
from . import hierarchy_atlas as atlas, hierarchy_math as geometry
from . import hierarchy_overview_routing as routing, hierarchy_windows_v2 as spatial
from . import hierarchy_fit as fitting, hierarchy_evaluate as original_score
from . import hierarchy_evaluate_cost_v5 as current_score, hierarchy_fixed_targets_cost_v5 as fixed_score
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features
from .jobs import spec, enqueue
from experiments.universality_capacity_20261028 import observed_training, profiles
from contextlib import contextmanager
import numpy as np
import sys
import time

REG=ROOT/'registrations/hierarchy-overview-charts-v1.json'
EXPERIMENT='UC-B2-H5-overview-charts-v1'
POPULATIONS=('fitted','65536','262144','262144-fixed65536')
MODELS=('root_window','root_local_anchors','local_window')
PARENT_DIRECTORY=atlas.directory
PARENT_REGISTRY=atlas.registry


def directory(ds):
    return ROOT/'hierarchy'/ds/'overview-charts-v1'


def score_seconds(ds,population):
    if population=='fitted':return 300
    if population=='65536':return 600
    return 2400 if ds=='monet' else 1800


def registry():
    r=read(REG)
    for b in r['sources']: checked(b)
    checked(r['parent']);checked(r['routing_registration'])
    return r


@contextmanager
def execution():
    """Only namespace, identity attribution and canonical ID hashing change."""
    saved=[]
    def set_value(module,name,value):
        saved.append((module,name,getattr(module,name)));setattr(module,name,value)
    try:
        for name,value in [('directory',directory),('registry',registry),('REG',REG)]: set_value(atlas,name,value)
        for module in (current_score,fixed_score,original_score):
            set_value(module,'subtruth',canonical_subtruth)
        set_value(fixed_score,'REG',REG);set_value(fixed_score,'registry',registry)
        set_value(fixed_score,'MODELS',('root_all',*MODELS))
        yield
    finally:
        for module,name,value in reversed(saved):setattr(module,name,value)


def margin(z,tree,deviation):
    z=np.asarray(z,np.float64);node=np.ones(len(z),np.int64);minimum=np.full(len(z),np.inf)
    for _ in range(4):
        delta=z[np.arange(len(z)),tree['axes'][node]]-tree['cuts'][node]
        last=np.abs(delta)/np.maximum(deviation[node],1e-30)
        minimum=np.minimum(minimum,last);node=node*2+(delta>=0)
    return minimum,last


def prepare(ds):
    start=time.monotonic();r=registry();out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    paths=r['inputs'][ds];old=read(checked(paths['prepare']));old_router=dict(np.load(checked(old['router'])))
    rp=read(checked(paths['routing_prepare']));tree=dict(np.load(checked(rp['tree'])))
    root_fit=read(checked(paths['global-fit']));root=np.load(checked(root_fit['coordinates']))
    owner=spatial.route(root,tree,4)-16;assert np.array_equal(owner,tree['training_owner'])
    assert np.array_equal(owner,spatial.route(root[::-1],tree,4)[::-1]-16)
    deviation=np.zeros(32,np.float64)
    for depth in range(4):
        nodes=spatial.route(root,tree,depth)
        for node in np.unique(nodes): deviation[node]=np.std(root[nodes==node,tree['axes'][node]].astype(np.float64))
    assert np.all(deviation[1:16]>0)
    metadata={k:old_router[k] for k in ('training_ids','training_rows','training_families')}
    np.savez_compressed(out/'router.npz',**tree,**metadata,split_deviation=deviation)
    # Hard links preserve all exact truth arrays and hashes without another copy.
    aliases={f'truth-clean-{tier}':PARENT_DIRECTORY(ds)/f'truth-clean-{tier}' for tier in atlas.TIERS}
    aliases['truth-fitted']=PARENT_DIRECTORY(ds)/'truth-fitted'
    aliases['truth-fixed65536-at-262144']=PARENT_DIRECTORY(ds)/'truth-fixed65536-at-262144-id-v3'
    links=[]
    for name,source in aliases.items():
        target=out/name;target.mkdir(exist_ok=True)
        for p in source.iterdir():
            assert p.is_file();dest=target/p.name;os.link(p,dest)
            assert p.stat().st_ino==dest.stat().st_ino and sha(p)==sha(dest)
        a,b=observed_training.load_truth(source),observed_training.load_truth(target)
        for key in ('offsets','ids','weights','cutoff','eligible_counts'): assert np.array_equal(a[key],b[key])
        links.append(dict(original=bind(source/'truth.json'),alias=bind(target/'truth.json')))
    immutable(out/'global-fit.json',root_fit)
    for pop in POPULATIONS:
        p=PARENT_DIRECTORY(ds)/(pop+'-root_all.json');immutable(out/p.name,read(p))
    before=atlas.directory
    with execution():
        assert atlas.directory(ds)==out and atlas.REG==REG and fixed_score.registry()['experiment_id']==EXPERIMENT
        assert current_score.subtruth is canonical_subtruth and fixed_score.subtruth is canonical_subtruth
        assert original_score.subtruth is canonical_subtruth
    assert atlas.directory is before
    immutable(out/'prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,router=bind(out/'router.npz'),
        original_source_preparation=paths['prepare'],overview_partition=paths['routing_prepare'],
        support_sha256=old['support_sha256'],source_bindings=old['source_bindings'],training_role=old['training_role'],
        prefix_rows=atlas.N,truth_aliases=links,leaf_counts=np.bincount(owner,minlength=16).tolist(),
        inherited_overview=paths['global-fit'],unchanged_root_profiles=[bind(PARENT_DIRECTORY(ds)/(p+'-root_all.json')) for p in POPULATIONS],
        role_policy='Same family-disjoint65536support and existing dev/calibration/reference roles; only membership follows the frozen2Doverview tree.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def graphs(ds):
    start=time.monotonic();r=registry();source,role,x=atlas.support(ds);out=directory(ds)
    prepared=read(out/'prepare.json');assert atlas.sha_bytes(x)==prepared['support_sha256']
    owner=np.load(checked(prepared['router']))['training_owner'];ids=np.asarray(role.ids)
    counts=np.bincount(owner,minlength=16);rows=np.flatnonzero(owner==int(np.argmax(counts)))
    tick=time.monotonic();ci,cd=geometry.nearest(x[rows[:256]],x[rows],ids[rows[:256]],ids[rows]);cold=time.monotonic()-tick
    tick=time.monotonic();wi,wd=geometry.nearest(x[rows[:256]],x[rows],ids[rows[:256]],ids[rows]);warm=time.monotonic()-tick
    assert np.array_equal(ci,wi) and np.array_equal(cd,wd)
    forecast=4*warm*len(x)/256+120
    immutable(out/'graph-cost-admission.json',dict(status='admitted' if forecast<1200-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),cold_seconds=cold,warm_seconds=warm,forecast_remaining_seconds=forecast,created_utc=now()))
    assert forecast<1200-(time.monotonic()-start)
    nn=np.empty((len(x),15),np.int32);dd=np.empty((len(x),15),np.float32);witnesses=[]
    for label in range(16):
        rows=np.flatnonzero(owner==label)
        a,b=geometry.nearest(x[rows],x[rows],ids[rows],ids[rows])
        witnesses.append(geometry.check_search(x[rows],x[rows],ids[rows],ids[rows],a,b,witnesses=2))
        nn[rows],dd[rows]=rows[a],b
    p=out/'graphs.npz';np.savez_compressed(p,local_indices=nn,local_distances=dd)
    immutable(out/'graphs.json',dict(status='complete',registration=bind(REG),dataset=ds,graphs=bind(p),
        preparation=bind(out/'prepare.json'),witnesses=witnesses,
        global_graph_inherited=r['inputs'][ds]['graphs'],target_scope='Newlocal source15 graphs within the frozen overview leaves. Same total support, different memberships and local targets; global graph/root layout unchanged.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


def fit(ds):
    registry()
    with execution(): fitting.run(ds,'local')


def project(ds):
    start=time.monotonic();r=registry();out=directory(ds);source,role,x=atlas.support(ds)
    prepared=read(out/'prepare.json');assert atlas.sha_bytes(x)==prepared['support_sha256']
    tree=dict(np.load(checked(prepared['router'])));owner=tree['training_owner']
    parent=read(checked(r['inputs'][ds]['projection']));old=np.load(checked(parent['arrays']))
    localfit=read(out/'local-fit.json');local=np.load(checked(localfit['coordinates']))
    rootfit=read(out/'global-fit.json');root=np.load(checked(rootfit['coordinates']));before=[atlas.sha_bytes(v) for v in (root,local)]
    aligned,transforms=geometry.align_charts(local,root,owner)
    q,pos,ev=atlas.query_pack(ds,PARENT_REGISTRY());qx=q['vectors'][pos];qi=q['ids'][pos]
    qo=spatial.route(old['queries_global'],tree,4)-16
    ro=spatial.route(old['reference_global'],tree,4)-16
    priorroute=read(checked(r['inputs'][ds]['routing_evaluation']));ra=np.load(checked(priorroute['per_query']))
    assert np.array_equal(qo[:4096],ra['overview_query_owner']) and np.array_equal(ro,ra['overview_reference_owner'])
    tick=time.monotonic();cn,cd=atlas.local_search(x,qx[4096:],role.ids,qi[4096:],owner,qo[4096:]);cold=time.monotonic()-tick
    tick=time.monotonic();wn,wd=atlas.local_search(x,qx[4096:],role.ids,qi[4096:],owner,qo[4096:]);warm=time.monotonic()-tick
    assert np.array_equal(cn,wn) and np.array_equal(cd,wd)
    forecast=4*warm*(262144+len(qx))/1024+180
    immutable(out/'projection-cost-admission.json',dict(status='admitted' if forecast<1200-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),cold_seconds=cold,warm_seconds=warm,forecast_remaining_seconds=forecast,created_utc=now()))
    assert forecast<1200-(time.monotonic()-start)
    ref=source.role('reference_clean',262144);tick=time.monotonic();rx=ref.materialize();read_seconds=time.monotonic()-tick
    assert np.array_equal(ref.ids,old['reference_ids'])
    arrays={k:old[k] for k in ('query_ids','query_positions','query_families','query_boundary_margin','reference_ids','queries_global','reference_global')}
    arrays.update(query_owner=qo,reference_owner=ro,training_owner=owner)
    arrays['overview_query_boundary_margin'],arrays['overview_query_last_margin']=margin(old['queries_global'],tree,tree['split_deviation'])
    costs={}
    for name,a,ids,labels in [('queries',qx,qi,qo),('reference',rx,ref.ids,ro)]:
        tick=time.monotonic();nn,dd=atlas.local_search(x,a,role.ids,ids,owner,labels);lookup=time.monotonic()-tick
        tick=time.monotonic()
        arrays[name+'_root_local_anchors']=geometry.interpolation(root,nn,dd)
        arrays[name+'_local']=geometry.interpolation(local,nn,dd)
        arrays[name+'_local_aligned']=geometry.interpolation(aligned,nn,dd)
        arrays[name+'_local_neighbors'],arrays[name+'_local_distances']=nn,dd
        costs[name]=dict(local_anchor_seconds=lookup,coordinate_seconds=time.monotonic()-tick)
        if name=='queries':
            rn,rd=atlas.local_search(x,np.ascontiguousarray(a[:32][::-1]),role.ids,np.ascontiguousarray(ids[:32][::-1]),owner,labels[:32][::-1])
            assert np.array_equal(nn[:32],rn[::-1]) and np.array_equal(dd[:32],rd[::-1])
            sn,sd=atlas.local_search(x,a[:1],role.ids,ids[:1],owner,labels[:1])
            assert np.array_equal(nn[:1],sn) and np.array_equal(dd[:1],sd)
            assert np.array_equal(arrays[name+'_local'][:32],geometry.interpolation(local,rn,rd)[::-1])
    sn,sd=atlas.local_search(x,qx,role.ids,qi,owner,qo^1)
    arrays['queries_sibling_aligned']=geometry.interpolation(aligned,sn,sd)
    assert before==[atlas.sha_bytes(v) for v in (root,local)]
    assert np.array_equal(root,np.load(checked(rootfit['coordinates'])))
    assert np.array_equal(local,np.load(checked(localfit['coordinates'])))
    assert np.array_equal(qo,spatial.route(old['queries_global'][::-1],tree,4)[::-1]-16)
    p=out/'projection.npz';np.savez_compressed(p,**arrays);np.savez_compressed(out/'frame-transforms.npz',**transforms)
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),experiment_id=EXPERIMENT,dataset=ds,
        arrays=bind(p),transforms=bind(out/'frame-transforms.npz'),preparation=bind(out/'prepare.json'),
        fits={m:bind(out/(m+'-fit.json')) for m in ('global','local')},truths=parent['truths'],
        inherited_projection=r['inputs'][ds]['projection'],routing_evidence=r['inputs'][ds]['routing_evaluation'],
        reference_loading_seconds=read_seconds,search_and_projection=costs,
        persistent_checks=dict(frozen_root_and_charts=True,source_lookup_reverse_singleton_exact=True,independent_interpolation_exact=True,ownership_matches_prior_coverage=True),
        boundary_scope='query_boundary_margin retains the original source-tree cohort for paired comparisons; overview margins separately use training split standard deviations. These are different questions.',
        timing_scope='New local lookup/interpolation plus inherited full root placement. Overview routing requires root placement first; reused root coordinates are not free in serving. Complete end-to-end latency is not newly benchmarked here.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


def score(ds,population,model):
    registry();assert model in MODELS
    if population=='fitted':assert model!='root_local_anchors'
    with execution():
        target=fixed_score if population=='262144-fixed65536' else current_score
        before=target.STAGE_SECONDS;target.STAGE_SECONDS=score_seconds(ds,population)
        try:target.score(ds,'262144' if population=='262144-fixed65536' else population,model)
        finally:target.STAGE_SECONDS=before


def compare(ds,population):
    registry();out=directory(ds)
    control_path=out/(population+'-within-partition-contrasts.json')
    original_write=original_score.immutable
    def separate_control_path(path,value):
        assert Path(path)==out/(population+'-contrasts.json')
        immutable(control_path,value)
    original_score.immutable=separate_control_path
    try:
        with execution(): original_score.compare(ds,population)
    finally: original_score.immutable=original_write
    comparisons=[]
    for model in (('root_window','local_window') if population=='fitted' else MODELS):
        paths=[PARENT_DIRECTORY(ds)/(population+'-'+model+'.json'),out/(population+'-'+model+'.json')]
        records=[read(p) for p in paths];b,a=[dict(np.load(checked(v['per_query']))) for v in records]
        assert records[0]['truth_manifest']['sha256']==records[1]['truth_manifest']['sha256']
        for key in ('query_ids','query_families','truth_offsets','truth_ids','truth_weights','budget_labels'):
            assert np.array_equal(a[key],b[key]),key
        c=profiles.mean_intervals(features(a)-features(b),a['query_families']);ci=np.asarray(c['ci95_percentile'])
        comparisons.append(dict(model=model,before=bind(paths[0]),after=bind(paths[1]),paired=c,
            useful_frontier=dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))))
    immutable(out/(population+'-partition-contrasts.json'),dict(status='complete',registration=bind(REG),dataset=ds,
        population=population,comparisons=comparisons,within_partition_controls=bind(control_path),
        feature_order=['recall:'+str(v) for v in a['budget_labels']]+['zero:'+str(v) for v in a['budget_labels']]+['coverage','mean_source_excess']+['unreachable:'+str(v) for v in profiles.TARGETS]+['loaded_candidates'],
        uncertainty='Conditional2000paired family intervals; exposed development roles, one frozen partition recipe per system.',
        interpretation='Across partitions, membership, local graph and local anchors change together. The unchanged-root filtering contrast and within-partition restricted-anchor versus local-coordinate controls distinguish exclusion, insertion and geometry; this is not a pure capacity or equal-FLOP comparison.',completed_utc=now()))


def density(ds):
    registry()
    with execution(): fixed_score.compare(ds)


def movement(ds):
    registry();out=directory(ds);p=read(out/'projection.json');a=np.load(checked(p['arrays']))
    root=np.load(checked(read(out/'global-fit.json')['coordinates'])).astype(np.float64)
    radius=float(np.sqrt(np.square(root-root.mean(0)).sum(1).mean()))
    columns=np.c_[np.linalg.norm(a['queries_local_aligned'][:4096].astype(np.float64)-a['queries_global'][:4096],axis=1),
                  np.linalg.norm(a['queries_local_aligned'][:4096].astype(np.float64)-a['queries_sibling_aligned'][:4096],axis=1)]/radius
    old=a['query_boundary_margin'][:4096]<.1;boundary=a['overview_query_boundary_margin'][:4096]<.1;last=a['overview_query_last_margin'][:4096]<.1
    groups={}
    for name,ix in [('all',np.arange(4096)),('original_source_boundary',np.flatnonzero(old)),('original_source_interior',np.flatnonzero(~old)),
                    ('overview_boundary',np.flatnonzero(boundary)),('overview_interior',np.flatnonzero(~boundary)),('overview_last_split_boundary',np.flatnonzero(last))]:
        if len(ix)>=30:groups[name]=dict(queries=len(ix),quantiles=np.quantile(columns[ix],[.1,.5,.9,.95,.99],axis=0).T.tolist(),mean_intervals=profiles.mean_intervals(columns[ix],a['query_families'][:4096][ix]))
    np.savez_compressed(out/'movement.npz',query_ids=a['query_ids'][:4096],query_families=a['query_families'][:4096],
                        original_source_boundary=old,overview_boundary=boundary,overview_last_split_boundary=last,displacement=columns)
    immutable(out/'movement.json',dict(status='complete',registration=bind(REG),dataset=ds,projection=bind(out/'projection.json'),
        per_query=bind(out/'movement.npz'),groups=groups,metric_order=['root_child_over_root_rms','sibling_over_root_rms'],quantiles=[.1,.5,.9,.95,.99],
        interpretation='Training-only alignment; original-source and overview-boundary cohorts are separate. Same-point view disagreement does not establish continuous transition smoothness.',completed_utc=now()))


def register():
    from .scheduler_v3 import admission_lock, charged_cpu_seconds
    from .hierarchy_score_cost_v5 import reviewed_copies
    parent=PARENT_REGISTRY();routing.registry()
    reviewed=reviewed_copies()
    sources=[__file__,current_score.__file__,fixed_score.__file__]
    for p in (atlas.REG,routing.REG,ROOT/'registrations/hierarchy-score-id-execution-v3.json'):
        sources += [b['path'] for b in read(p)['sources']]
    sources += [RUNTIME/'hierarchy_seams.py',RUNTIME/'hierarchy_score_cost_v5.py'];sources=list(dict.fromkeys(map(str,sources)))
    inputs={}
    for ds in ('openalex','monet'):
        folder=PARENT_DIRECTORY(ds)
        inputs[ds]={name:bind(folder/(name+'.json')) for name in ('prepare','graphs','global-fit','projection')}
        inputs[ds].update(routing_prepare=bind(folder/'overview-routing-prepare-v1.json'),routing_evaluation=bind(folder/'overview-routing-evaluation-v1.json'))
        for pop in ('262144','262144-fixed65536'):
            # Inspect complete initial larger profiles before admitting another architecture.
            assert read(folder/(pop+'-local_window.json'))['status']=='complete'
            inputs[ds][pop+'_local_profile']=bind(folder/(pop+'-local_window.json'))
    budgets=[(2,60,2,False),(4,1200,4,True),(2,1200,2,False),(4,300,2,False),
             (6,600,2,False),(6,2400,2,False),(6,1800,2,False),(8,300,2,False),(4,120,2,False)]
    newcpu=sum(n*(seconds+20)*(threads+1) for n,seconds,threads,gpu in budgets)/3600
    newgpu=sum(n*(seconds+20) for n,seconds,threads,gpu in budgets if gpu)/3600
    closed_cpu=closed_gpu=hierarchy_cpu=0.;pending_cpu=pending_gpu=0.;terminal=set()
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        s=read(p.parent/'spec.json');v=read(p);cost=charged_cpu_seconds(v,p.parent);closed_cpu+=cost;closed_gpu+=v.get('gpu_stage_seconds',0);terminal.add(s['id'])
        if s['card'] in ('U7','U8'):hierarchy_cpu+=cost
    for p in (ROOT/'accounting').glob('*.json'):
        v=read(p)
        if 'cpu_seconds' in v:closed_cpu+=v['cpu_seconds'];closed_gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'queue').glob('*.json'):
        s=read(checked(read(p)['spec']))
        if s['id'] in terminal:continue
        c=(s['seconds']+20)*(s['threads']+1);pending_cpu+=c;pending_gpu+=s['seconds']+20 if s['gpu'] else 0
        if s['card'] in ('U7','U8'):hierarchy_cpu+=c
    assert hierarchy_cpu/3600+newcpu<55,'Wait for completed screens to release bounded reservations; no envelope extension'
    assert (closed_cpu+pending_cpu)/3600+newcpu<232 and (closed_gpu+pending_gpu)/3600+newgpu<24
    with admission_lock(ROOT):
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            parent=bind(atlas.REG),routing_registration=bind(routing.REG),sources=[bind(p) for p in sources],datasets=parent['datasets'],inputs=inputs,
            cost_source_review=reviewed,score_stage_seconds={ds:{p:score_seconds(ds,p) for p in POPULATIONS} for ds in inputs},
            question='Do the observed coverage gains from learned-overview windows become useful reusable2Dlocal geometry for unseen points?',
            hypothesis='The frozen overview partition preserves substantially more full-source mass in MONET and moderately more in OpenAlex. Rebuilding local graphs/charts within those windows may convert this into higher recall, but root interpolation, graph targets and insertion anchors may erase the ceiling gain.',
            intervention='Use the alreadyfrozen H2 overview depth4 tree, same65536reserved training support and unchangedglobal2Droot. Build exactsource15localgraphs and fit the original H1native2D/200epoch recipe. No new routing fit, depth/seed sweep, overlap, embedding, dataset or source relationships.',
            controls='Rootall inherited unchanged; rootwindow changes only candidate membership; root_local_anchors changes insertion anchors in unchangedrootcoordinates; local_window changes to newlyfittedlocalcoordinates. Compare each appropriatecontrol with originalsource-partition H1 and within thenewpartition. No equalFLOPs claim; localgraph/negative populations followwindowmembership.',
            roles='Samefamilydisjoint65536train,4096exposeddev,1024calibration,clean65536/262144prefixesandfixed65536targets. Fitted512supportqueriesseparate; no confirmation/protectedresults or replication.',
            insertion='Overview source15anchor placement first, then frozenoverviewtree routing, then exact15traininganchors inthatleaf. Independent query placement; no newpoint/reference fitting. Byteidenticaloverview andoldchartcoordinates are required afterprojection/reload.',
            cohorts='Retainoriginalsourceboundarymaskforpairedquality/cohort comparisons. Separatelydefineoverviewboundaryasminimumancestor absoluteaxisdistance dividedby trainingnodestd<.1, withfinalsplitcohortseparate. No thresholdtuning.',
            profiles='Fullsource denominator, sixbudgets, zeros/tails/inversebudgets/sourceexcess/density/payload, paired2000familyintervals, current/fixedtargetdensitymonotonicity and train-alignedroot/siblingseams. Coverageceilingsarenotquality.',
            qualification='Reusequalified2Dnativefit, exactGPUanchor, spatialrouterandcanonicalID/scorer sources; hardlinktruthidentity checks, adapternamespace restore, prioroverviewownership agreement, FP64graphwitnesses, reverse/singleton anchors/interpolation andfrozenstate checks execute beforedependent outcomes.',
            execution_adapter='Process-local path/registration substitution only for unchanged H1fit/scorer/compare functions; canonicalIDsubtruthadapterretained. Newgraph andprojection modules explicit. Alloriginalsourcefilesandreceipts remainimmutable.',
            gates=dict(useful_B15_lower=.005,B2000_lower_guard=-.005,zero_B15_upper_guard=.01,interpretation='Exploratoryfrontier,notpromotionorfamilyrejection'),
            forecast=dict(new_gpu_stage_hours_with_scheduler_margin=newgpu,new_cpu_core_hours_full_bound=newcpu,
                hierarchy_total_cpu_bound=hierarchy_cpu/3600+newcpu,campaign_total_cpu_bound=(closed_cpu+pending_cpu)/3600+newcpu,
                campaign_total_gpu_bound=(closed_gpu+pending_gpu)/3600+newgpu,new_retained_disk_gib_bound=.25,stages=42,
                scope='Allenrolledpendingfullboundsplusactualclosedcost; futuredynamicdensitytiersstillneedtheircalibrationandglobaladmission.'),
            stopping='Oneattemptpercell; graphandprojection1200seconds withwarmcalibrationforecast beforefullwork. Scoring:fitted300s,65536reference600s,largerMONET2400s/largerOpenAlex1800s. These prospectivebounds useobservedH1cost forecasts and allowincreasedcoveredmass; unchanged4xpilot+60formula is remeasured beforedevscoring. Fitdeadlinehour32, numericdeadlinehour35. No gate/rosterchange or automatic repeatedrecipe.'))
        def add(ds,action,args,seconds,disk,outputs,deps=(),gpu=False,fit=False,threads=2,priority=17):
            name='25-overview-charts-'+action+'-'+ds+('-'+'-'.join(args) if args else '')
            j=spec(name,MODULE+'.hierarchy_overview_charts',[action,ds,*args],threads=threads,memory=8,seconds=seconds,disk=disk,
                   gpu=gpu,fit=fit,outputs=outputs,card='U8',experiment=EXPERIMENT,registration=REG,sources=sources)
            j['priority']=priority
            if gpu:j['env']={'CUBLAS_WORKSPACE_CONFIG':':4096:8','NVIDIA_TF32_OVERRIDE':'0'}
            enqueue(j,deps)
        for ds in inputs:
            out=directory(ds)
            add(ds,'prepare',[],60,.002,[out/'prepare.json'])
            add(ds,'graphs',[],1200,.009,[out/'graphs.json'],[dict(path=str(out/'prepare.json'),status='complete')],gpu=True,threads=4)
            add(ds,'fit',[],1200,.005,[out/'local-fit.json'],[dict(path=str(out/'graphs.json'),status='complete')],fit=True)
            add(ds,'project',[],1200,.05,[out/'projection.json'],[dict(path=str(out/'local-fit.json'),status='complete')],gpu=True,threads=4)
            for pop in POPULATIONS:
                models=('root_window','local_window') if pop=='fitted' else MODELS
                for model in models:add(ds,'score',[pop,model],score_seconds(ds,pop),.004,[out/(pop+'-'+model+'.json')],[dict(path=str(out/'projection.json'),status='complete')])
                deps=[dict(path=str(p/(pop+'-'+model+'.json')),status='complete') for p in (out,PARENT_DIRECTORY(ds)) for model in models]
                add(ds,'compare',[pop],300,.003,[out/(pop+'-partition-contrasts.json')],deps)
            deps=[dict(path=str(out/(p+'-'+m+'.json')),status='complete') for p in POPULATIONS[1:] for m in MODELS]
            add(ds,'density',[],120,.003,[out/'262144-fixed65536-contrasts.json'],deps)
            add(ds,'movement',[],120,.002,[out/'movement.json'],[dict(path=str(out/'projection.json'),status='complete')])
    print(json.dumps(dict(registration=str(REG),forecast=read(REG)['forecast']),indent=2))


if __name__=='__main__': globals()[sys.argv[1]](*sys.argv[2:])
