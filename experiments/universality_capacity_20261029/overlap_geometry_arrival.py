"""H17: complete geometry-by-arrival controls and arrival-matched overlap effects."""
from .common import *
from . import overlap_context as parent,overlap_context_evaluate as evaluation,capacity_dimension
from .hierarchy_seams import features,summary
from .window_population_evaluate import feature_names
from .jobs import spec,enqueue
from experiments.universality_capacity_20261028 import profiles
from contextlib import contextmanager
import numpy as np
import sys,time,shutil,math

REG=ROOT/'registrations/hierarchy-overlap-geometry-arrival-v1.json'
QUAL=ROOT/'reports/hierarchy-overlap-geometry-arrival-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-overlap-geometry-arrival-enrollment-v1.json'
EXPERIMENT='UC-B2-H17-overlap-geometry-arrival-v1'
ORIGINAL_DIRECTORY=parent.directory
def directory(ds):return ROOT/'hierarchy'/ds/'overlap-geometry-arrival-v1'
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def root_layouts(ds,branch):
    r=registry();root=np.load(checked(read(checked(r['inputs'][ds]['global_fit']))['coordinates']))
    roles=np.load(checked(read(directory(ds)/'prepare.json')['roles']))
    local={c:root[parent.kernel.member_rows(roles['contexts'],roles['training_owner'],c)] for c in range(16)} if branch=='local' else None
    return root,local


@contextmanager
def execution():
    saved=(parent.directory,parent.registry,parent.REG,parent.layouts,parent.immutable,evaluation.immutable)
    def record(path,value):
        immutable(path,dict(value,execution_registration=bind(REG),geometry='unchanged global overview coordinates restricted to each fixed context',
            scientific_model='overview_context_attraction' if value.get('model')=='attraction' else value.get('model'),
            model_scope='The internal local/attraction array key refers to context-specific placement in unchanged root geometry, not a new native local fit.'))
    parent.directory=directory;parent.registry=registry;parent.REG=REG;parent.layouts=root_layouts;parent.immutable=record;evaluation.immutable=record
    try:yield
    finally:parent.directory,parent.registry,parent.REG,parent.layouts,parent.immutable,evaluation.immutable=saved


def qualify():
    r=registry()
    for b in r['qualifications'].values():assert read(checked(b))['status']=='passed'
    previous=(parent.directory,parent.registry,parent.REG,parent.layouts,parent.immutable,evaluation.immutable)
    with execution():
        assert parent.REG==REG and parent.registry()['experiment_id']==EXPERIMENT and parent.layouts is root_layouts
        assert parent.directory('monet')==directory('monet')
    assert previous==(parent.directory,parent.registry,parent.REG,parent.layouts,parent.immutable,evaluation.immutable)
    immutable(QUAL,dict(status='passed',registration=bind(REG),qualified_kernels_inherited=r['qualifications'],namespace_restored_exact=True,
        real_validation_contract='All5120queries and262144reference root/owner outputs must remain exact; within all16contexts the new barycentric root output must match H16root_anchor bitwise. Only attraction in root geometry is new.',completed_utc=now()))


def normalize(value,roles):
    value=dict(value)
    for key in ('query_ids','query_families','query_owner'):assert np.array_equal(value[key],roles[key][:4096]),key
    source_boundary=roles['query_boundary_margin'][:4096]<.1;overview_boundary=roles['overview_query_boundary_margin'][:4096]<.1
    if 'original_source_boundary' in value:
        assert np.array_equal(value['original_source_boundary'],source_boundary) and np.array_equal(value['boundary'],overview_boundary)
    else:
        assert np.array_equal(value['boundary'],source_boundary)
        if 'overview_boundary' in value:assert np.array_equal(value['overview_boundary'],overview_boundary)
    value['original_source_boundary']=source_boundary;value['boundary']=overview_boundary
    assert np.array_equal(value['inverse_budget'],profiles.inverse_budgets(value))
    return value


def prepare(ds):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';out=directory(ds);out.mkdir(parents=True,exist_ok=True);inp=r['inputs'][ds]
    source=checked(inp['context_prepare']);os.link(source,out/'prepare.json');assert sha(source)==sha(out/'prepare.json');roles=np.load(checked(read(source)['roles']))
    # Existing context-anchor coordinates also support the complete-serving
    # comparison and are never regenerated under a new geometry identity.
    source=checked(inp['context_controls_projection']);os.link(source,out/'controls-projection.json');assert sha(source)==sha(out/'controls-projection.json')
    bindings={}
    for name,b in inp['profiles'].items():
        record=read(checked(b));raw=dict(np.load(checked(record['per_query'])));value=normalize(raw,roles)
        for key in raw:
            if key!='boundary':assert np.array_equal(raw[key],value[key],equal_nan=True) if raw[key].dtype.kind in 'fc' else np.array_equal(raw[key],value[key]),key
        path=out/(name+'.npz');np.savez_compressed(path,**value);groups={}
        for group,ix in [('all',np.arange(4096)),('overview_boundary',np.flatnonzero(value['boundary'])),('overview_interior',np.flatnonzero(~value['boundary'])),('original_source_boundary',np.flatnonzero(value['original_source_boundary'])),('original_source_interior',np.flatnonzero(~value['original_source_boundary']))]:
            if len(ix)<30:continue
            s=summary(profiles.subset(value,ix));s['overview_window_cohorts']=s.pop('source_window_cohorts');groups[group]=s
        immutable(out/(name+'.json'),dict(status='complete',registration=bind(REG),dataset=ds,model=name,inherited_profile=b,per_query=bind(path),groups=groups,density=record['density'],truth_manifest=record['truth_manifest'],new_rank_seconds=0,
            scope='Exact retained numerical sufficient statistics; only boundary metadata standardized to the explicit overview/source convention. No ranking/target/coordinate or evaluation-role change.',completed_utc=now()));bindings[name]=bind(out/(name+'.json'))
    immutable(out/'execution-prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,profiles=bindings,context_preparation=inp['context_prepare'],elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def project(ds):
    registry();assert read(QUAL)['status']=='passed';out=directory(ds)
    with execution():parent.project(ds,'local')
    new=np.load(checked(read(out/'local-projection.json')['arrays']));old=np.load(checked(read(out/'controls-projection.json')['arrays']))
    for c in range(16):
        for key in (f'qpos_{c}',f'rpos_{c}'):assert np.array_equal(new[key],old[key]),key
        for role in ('queries','reference'):assert np.array_equal(new[f'{role}_bary_{c}'],old[f'{role}_root_anchor_{c}'])
    immutable(out/'projection-verified.json',dict(status='complete',registration=bind(REG),dataset=ds,projection=bind(out/'local-projection.json'),matched_barycenter=bind(out/'controls-projection.json'),
        every_context_every_reference_and_query_barycenter_exact=True,scope='Only independent attraction on unchanged overview geometry is new. The original H16 projection kernel reconstructs root/owner and independent arrival invariants.',completed_utc=now()))


def score_attempt(ds):
    registry();out=directory(ds)
    if (out/'projection-verified.json').exists():
        with execution():evaluation.score(ds,'attraction')
        result=dict(scientific_status='complete',profile=bind(out/'attraction.json'))
    else:result=dict(scientific_status='unresolved',reason='Root-attraction projection did not pass complete parity checks.')
    immutable(out/'score-attempt.json',dict(status='complete',registration=bind(REG),dataset=ds,**result,completed_utc=now()))


def movement(ds):
    registry();out=directory(ds)
    if not (out/'projection-verified.json').exists():
        immutable(out/'movement.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No verified root-attraction projection.',completed_utc=now()));return
    with execution():evaluation.movement(ds)


def compare(ds):
    r=registry();out=directory(ds);bindings=dict(read(out/'execution-prepare.json')['profiles']);data={}
    if (out/'attraction.json').exists():bindings['context_root_attraction']=bind(out/'attraction.json')
    for name,b in bindings.items():data[name]=dict(np.load(checked(read(checked(b))['per_query'])))
    contrasts=[('geometry_at_barycenter',dict(context_root_bary=-1,context_native_bary=1),True),
        ('geometry_after_attraction',dict(context_root_attraction=-1,context_native_attraction=1),True),
        ('attraction_on_root',dict(context_root_bary=-1,context_root_attraction=1),True),
        ('attraction_on_native',dict(context_native_bary=-1,context_native_attraction=1),True),
        ('geometry_arrival_interaction',dict(context_root_bary=1,context_root_attraction=-1,context_native_bary=-1,context_native_attraction=1),True),
        ('overlap_at_barycenter',dict(owner_bary=-1,context_native_bary=1),False),
        ('overlap_after_attraction',dict(owner_attraction=-1,context_native_attraction=1),False),
        ('overlap_arrival_interaction',dict(owner_bary=1,owner_attraction=-1,context_native_bary=-1,context_native_attraction=1),False)]
    rows=[];missing=[]
    for name,coefs,same in contrasts:
        absent=[m for m in coefs if m not in data]
        if absent:missing.append(dict(name=name,missing_models=absent));continue
        base=data[next(iter(coefs))]
        for model in coefs:
            for key in ('query_ids','query_families','query_owner','boundary','original_source_boundary','truth_offsets','truth_ids','truth_weights','budget_labels','requested_budget'):assert np.array_equal(base[key],data[model][key]),key
            if same:
                assert np.max(np.abs(base['coverage']-data[model]['coverage']))<1e-12
                assert np.array_equal(base['eligible_reference_count'],data[model]['eligible_reference_count'])
        delta=sum(c*features(data[m]) for m,c in coefs.items());families=base['query_families'];cohorts=dict(all=np.arange(4096),overview_boundary=np.flatnonzero(base['boundary']),overview_interior=np.flatnonzero(~base['boundary']),original_source_boundary=np.flatnonzero(base['original_source_boundary']),original_source_interior=np.flatnonzero(~base['original_source_boundary']))
        cohorts.update({f'overview_window_{c}':np.flatnonzero(base['query_owner']==c) for c in range(16)})
        groups={label:profiles.mean_intervals(delta[ix],families[ix]) for label,ix in cohorts.items() if len(ix)>=30};ci=np.asarray(groups['all']['ci95_percentile'])
        rows.append(dict(name=name,coefficients=coefs,same_visibility=same,groups=groups,useful_frontier=None if name.endswith('interaction') else dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))))
    immutable(out/'contrasts.json',dict(status='complete',registration=bind(REG),dataset=ds,inputs=bindings,comparisons=rows,unavailable=missing,scientific_status='partial' if missing else 'complete',feature_names=feature_names(data['owner_bary']),
        validity='Identical query/family/target/denominator and canonical source/overview cohort identities; exact same coverage for geometry/arrival contrasts within expanded contexts.',
        mechanism='Expanded-context2x2geometry-by-arrival factorial; owner-versus-overlap2x2context-by-arrival system contrast. Overlap changes training graph,negativepool,anchors,visibility andmemberwork,so it does not isolate any one of these causes.',
        utility='Full absolute/tail/coverage/sourceexcess/density profiles plus all-context serving and movement. No new fit,scale,stepcount or threshold tuning.',uncertainty='Conditional2000family intervals for4096exposed families and fixed maps; not independent fit/draw or simultaneous inference.',promotion='Not assessed',completed_utc=now()))


def register():
    from . import overlap_geometry_arrival_performance as performance
    from .scheduler_v3 import admission_lock,campaign_disk_used
    from .operational import contract
    assert not REG.exists();old=parent.registry();inputs={}
    for ds,inp in old['inputs'].items():
        out=ORIGINAL_DIRECTORY(ds);assert read(out/'contrasts.json')['scientific_status']=='complete'
        inputs[ds]=dict(inp,context_prepare=bind(out/'prepare.json'),context_controls_projection=bind(out/'controls-projection.json'),context_native_projection=bind(out/'local-projection.json'),
            prior_contrasts=bind(out/'contrasts.json'),profiles=dict(context_root_bary=bind(out/'root_anchor.json'),context_native_bary=bind(out/'bary.json'),context_native_attraction=bind(out/'attraction.json'),
                owner_bary=bind(parent.overview.directory(ds)/'262144-local_window.json'),owner_attraction=bind(parent.arrival.directory(ds,'overview')/'262144-attraction.json')))
    paths=list(dict.fromkeys([__file__,performance.__file__,*[b['path'] for b in old['sources']],*[b['path'] for b in read(parent.arrival.REG)['sources']]]));jobs=[]
    def need(path,status='complete'):return dict(path=str(path),**({} if status is None else dict(status=status)))
    def draft(action,ds='shared',seconds=180,threads=2,memory=8,disk=.002,gpu=False,outputs=(),deps=()):
        jid='48-overlap-geometry-arrival-'+action+'-'+ds;jobs.append(dict(id=jid,action=action,dataset=ds,seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,outputs=list(map(str,outputs)),dependencies=list(deps)));return ROOT/'jobs'/jid/'receipt.json'
    draft('qualify',seconds=120,memory=2,outputs=[QUAL])
    for ds in inputs:
        out=directory(ds);draft('prepare',ds,seconds=180,memory=6,disk=.014,outputs=[out/'execution-prepare.json'],deps=[need(QUAL,'passed')])
        project_receipt=draft('project',ds,seconds=1200,threads=4,memory=14,disk=.045,gpu=True,outputs=[out/'projection-verified.json'],deps=[need(out/'execution-prepare.json')])
        score_receipt=draft('score_attempt',ds,seconds=900,memory=10,disk=.005,outputs=[out/'score-attempt.json'],deps=[need(project_receipt,None)])
        draft('movement',ds,seconds=180,memory=6,disk=.004,outputs=[out/'movement.json'],deps=[need(project_receipt,None)])
        draft('performance',ds,seconds=600,threads=4,memory=12,disk=.003,gpu=True,outputs=[out/'performance.json'],deps=[need(project_receipt,None)])
        draft('compare',ds,seconds=240,memory=6,disk=.003,outputs=[out/'contrasts.json'],deps=[need(out/'execution-prepare.json'),need(score_receipt,None)])
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[]
        for p in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(p)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
        peak=actual+sum(j['disk_gib'] for j in pending)+sum(j['disk'] for j in jobs)+.02+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60
        assert shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        quals=[j for j in pending if j['id'].startswith('47-window-reference-cache-qualify_real-')];scores=[j for j in pending if j['id'].startswith('47-window-reference-cache-attempt-')]
        assert all(j['threads']==2 and not j['gpu'] and j['memory_gib']==12 for j in quals+scores)
        schedule=sum(j['seconds']+20 for j in [*pending,*jobs] if j not in quals+scores)+math.ceil(len(quals)/4)*920+math.ceil(len(scores)/4)*1820
        assert datetime.now(timezone.utc).timestamp()+schedule<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),parents=[bind(parent.REG),bind(parent.arrival.REG)],sources=[bind(p) for p in paths],inputs=inputs,
            qualifications=dict(context_ranks=bind(parent.QUAL),context_placement=bind(parent.GPUQUAL)),kernel=old['kernel'],
            hypothesis='H16nativegeometry alone is small/unresolved inOpenAlex and harmful inMONET, whileattractionhelpsboth. A missingroot-geometryattractioncell distinguishes newgeometry from changedplacement. Comparing oldowner andexpandedcharts atmatchedarrival prevents attributing arrival gains tooverlap.',
            design='One newoverview-context-attractioncell per dataset. Complete2x2geometry(root/native)byarrival(bary/attraction) withinidenticalexpandedcontexts. Reuseoldownerbary/attraction for2x2context(owner/onehop)byarrival. No newfit/graph,penalty,sampler,seed,dimension orstepcount.',
            roles='SameH16two datasets,65536uniquesupport/fixedcontexts,262144cleanrefs,4096exposeddevelopmentfamilies and1024calibrationarrivals. Frozen source truth/targetties andfullpopulationbudgets. No confirmation/reserve,newdata orfit/drawreplication.',
            identifiability='Root/native geometry comparison after matchingcontextanchors,visibility andarrival rule. Overlapcomparisonaftermatchingarrival is a systemtradeoff; changedsourcegraphs/negativepools/anchors/coverage/membershipworkremainconfounded. Neither independentcontexts nor rootattraction establish sharing across learnedscales orcontextsupervision.',
            validity='Reusequalifiedsamechartsource/rank/arrival kernels;namespaceadapterrestoresalloriginalobjects. Alloldrootcoordinates/owners and everycontextbarycentricrootoutput exactlymatchH16controls beforeverifiedprojection. Same singleton/reverse/mixed/duplicate/reloadinvariants,completecontextemission andfrozenroot/support.',
            evaluation='Fullsixbudget/tail/coverage/inverse/sourceexcess/collisiondensityandboundary/windowprofiles. Sameoriginal margins,conditional2000familyintervals. All-contextwarm/cold serving andtraining-onlysamepointseam/versionmovement. Rootoverviewitselfneverchanges.',
            gates=old['gates'],promotion='Not assessed',stopping='Oneattemptperstage:projection1200s,score900s,performance600s,existing4xcalibrationforecastformulas. No unchangedretry,gate/role/boundchange or automaticpopulationexpansion. Failednewcellleavesindependentlyreusedoverlapcomparisonavailable.',
            forecasts=dict(**bounds,new_stage_disk_reservations_gib=sum(j['disk'] for j in jobs),new_retained_gib_bound=sum(j['disk'] for j in jobs)+.02,actual_storage_gib=actual,prospective_storage_with_all_reservations_and_closeout_gib=peak,
                serial_new_and_old_other_plus_four_worker_cachequalification_and_score_waves_seconds=schedule,scope='Fullunfinishedbounds/physicalstorage/closeout; no materializedcredit. NewH17fullyserialized inforecast; onlyknown2thread/12GiB H14CPUphases overlapfourways. Runtimeguards/deadline remain.'),stages=jobs))
        for d in jobs:
            module=MODULE+'.overlap_geometry_arrival';args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            if d['action']=='performance':module=MODULE+'.overlap_geometry_arrival_performance';args=['run',d['dataset']]
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],outputs=d['outputs'],card='U8',experiment=EXPERIMENT,registration=REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']=39
            if d['gpu']:j['env']={'CUBLAS_WORKSPACE_CONFIG':':4096:8','NVIDIA_TF32_OVERRIDE':'0'}
            enqueue(j,[need(ENROLLED),*d['dependencies']])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[j['id'] for j in jobs],forecast=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
