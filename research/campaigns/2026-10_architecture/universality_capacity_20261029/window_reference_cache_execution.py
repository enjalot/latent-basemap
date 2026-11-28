"""H14 successor: memoize immutable reference identity checks, preserve ranks."""
from .common import *
from . import window_population_four_million as study,window_population_four_million_evaluate as evaluation
from . import reference_identity_cache as cached,window_population_partition_score_v2 as original,capacity_dimension
from .hierarchy_score_ids_v3 import canonical_subtruth
from .jobs import spec,enqueue
from experiments.universality_capacity_20261028 import profiles,observed_training
from experiments.benchmark_20261019 import truth,metrics,map_rank_tree
from contextlib import contextmanager
import numpy as np
import sys,time,math,shutil

REG=ROOT/'registrations/hierarchy-window-reference-cache-execution-v2.json'
QUAL=ROOT/'reports/hierarchy-window-reference-cache-qualification-v2.json'
ENROLLED=ROOT/'audits/hierarchy-window-reference-cache-enrollment-v2.json'
EXPERIMENT='UC-B2-H14-reference-cache-execution-v2'
ORIGINAL_DIRECTORY=study.directory
def directory(ds):return ROOT/'hierarchy'/ds/'window-four-million-reference-cache-v2'
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def qualify():
    start=time.monotonic();registry();rng=np.random.default_rng(301030142);checks=[]
    for dim in (2,3):
        for kind in ('random','duplicates','all_tied'):
            x=rng.normal(size=(512,19)).astype(np.float32)
            if kind=='duplicates':x[:32]=x[0]
            if kind=='all_tied':x[:]=x[0]
            ids=rng.permutation(np.arange(512,dtype=np.int64)*17+9);qi=ids[:64];ro=np.arange(512)%16;qo=ro[:64]
            rm=rng.normal(size=(512,dim)).astype(np.float32);rm[:48]=0
            if kind=='all_tied':rm[:]=0
            qm=rm[:64].copy();tr=truth.build_truth(x[:64],x[:256],qi,ids[:256],'cosine')
            fixed=dict(tr,reference_ids_sha256=truth.array_sha256(ids),reference_ids_set_sha256=truth.array_sha256(np.sort(ids)))
            for n,target in ((256,tr),(512,fixed)):
                a=original.partitioned_score(qm,rm[:n],qi,ids[:n],target,qo,ro[:n],True)
                b=cached.partitioned_score(qm,rm[:n],qi,ids[:n],target,qo,ro[:n],True);count=original.identical_arrays(a,b)
                for row in range(64):
                    take=np.flatnonzero((ro[:n]==qo[row])&(ids[:n]!=qi[row]));distance=np.zeros(len(take),np.float64)
                    for axis in range(dim):
                        d=rm[take,axis].astype(np.float64)-np.float64(qm[row,axis]);distance+=d*d
                    order=np.lexsort((ids[take],distance))[:15];assert np.array_equal(b['map_top15_reference_positions'][row],take[order]);assert np.array_equal(b['map_top15_distance_squared'][row],distance[order])
                ix=np.r_[63:0:-1,0,7,7];use=canonical_subtruth(target,ix,qi[ix]);v=cached.partitioned_score(qm[ix],rm[:n],qi[ix],ids[:n],use,qo[ix],ro[:n],True);original.identical_arrays(profiles.subset(b,ix),v)
                checks.append(dict(dimension=dim,kind=kind,references=n,exact_arrays=count,all_rows_top15_oracle=True,reordered_duplicate_exact=True,cache=b['reference_identity_cache']))
    identity=cached.IdentityNumpy(ids);before=identity.ids.copy();external=ids.copy();own=cached.IdentityNumpy(external);external[0]=-1;assert np.array_equal(own.ids,before)
    try:identity.ids[0]=-1
    except ValueError:pass
    else:raise AssertionError('Cached identities writable')
    try:cached.IdentityNumpy(np.array([1,1]))
    except ValueError:pass
    else:raise AssertionError('Duplicate IDs accepted')
    broken=dict(fixed,reference_ids_set_sha256='wrong')
    try:cached.partitioned_score(qm,rm,qi,ids,broken,qo,ro,True)
    except ValueError:pass
    else:raise AssertionError('Reference identity check bypassed')
    immutable(QUAL,dict(status='passed',registration=bind(REG),checks=checks,owned_immutable_identity_and_invalid_set_rejection=True,
        scope='Original tree/metric/validation/owner-assembly bytecode is cloned with private memoization only for exact owned reference-ID object identity. No imported module/NumPy patch. All source/map ties, self exclusion, zero coverage, fixed-target/full-budget arrays and row ordering retained.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def prepare(ds):
    r=registry();assert read(QUAL)['status']=='passed';out=directory(ds);out.mkdir(parents=True,exist_ok=True);old=ORIGINAL_DIRECTORY(ds);aliases=[]
    names=['prepare.json','baseline-subsets.json','projection-d2.json','projection-d3.json']
    names += [p.name for p in sorted(old.glob('1000000-*.json')) if not p.name.endswith(('cost.json','attempt.json','contrasts.json'))]
    names += [pop+'-'+model+'.json' for pop in study.POPULATIONS[1:] for model in ('global_d2','global_d3')]
    for name in names:
        p=old/name;assert read(p)['status']=='complete';target=out/name;os.link(p,target);assert sha(p)==sha(target);aliases.append(dict(original=bind(p),alias=bind(target)))
    immutable(out/'execution-prepare.json',dict(status='complete',registration=bind(REG),scientific_registration=bind(study.REG),dataset=ds,aliases=aliases,
        scope='Exact existing projection, roles and baseline manifests; arrays remain at their original retained bindings. No new coordinates or targets.',completed_utc=now()))


def qualify_real(ds,model):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';out=directory(ds);pre=read(out/'prepare.json');roles=np.load(checked(pre['roles']))
    dim=study.dimension(model);pr=read(out/f'projection-d{dim}.json');a=np.load(checked(pr['arrays']));key=study.KEYS[model];qm,rm=a['queries_'+key],a['reference_'+key]
    qi=np.asarray(roles['query_ids'],np.int64);ri=np.asarray(roles['reference_ids'],np.int64);qo,ro=a['query_owner'],a['reference_owner'];cal=np.arange(4096,5120)
    ix=np.asarray([cal[np.flatnonzero(qo[cal]==c)[0]] for c in range(16)]);assert ix.tolist()==r['calibration_witness_positions'][ds]
    checks=[]
    for pop,tkey in [('4000000','current_truth'),('4000000-fixed1000000','fixed_truth')]:
        tr=observed_training.load_truth(checked(pre[tkey]).parent);use=canonical_subtruth(tr,ix,qi[ix])
        tick=time.monotonic();before=original.partitioned_score(qm[ix],rm,qi[ix],ri,use,qo[ix],ro,True);old_s=time.monotonic()-tick
        tick=time.monotonic();after=cached.partitioned_score(qm[ix],rm,qi[ix],ri,use,qo[ix],ro,True);new_s=time.monotonic()-tick
        count=original.identical_arrays(before,after);checks.append(dict(population=pop,calibration_queries=16,exact_arrays=count,original_seconds=old_s,cached_seconds=new_s,cache=after['reference_identity_cache']))
    immutable(out/(model+'-qualification.json'),dict(status='passed',registration=bind(REG),dataset=ds,model=model,projection=bind(out/f'projection-d{dim}.json'),checks=checks,
        calibration_positions=ix.tolist(),scope='All16owners, full4M references, both target definitions; complete numerical array parity. Ordered instrument-free observations on shared host, not latency-tail or causal speedup estimates.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


@contextmanager
def execution():
    old_directory,old_score,old_write=study.directory,evaluation.measured_score,evaluation.immutable
    def record(path,value):old_write(path,dict(value,execution_registration=bind(REG),execution_strategy='same original numerical function bytecode with immutable reference-identity memoization'))
    study.directory=directory;evaluation.measured_score=cached.partitioned_score;evaluation.immutable=record
    try:yield
    finally:study.directory,evaluation.measured_score,evaluation.immutable=old_directory,old_score,old_write


def attempt(ds,population,model):
    r=registry();out=directory(ds);tag=population+'-'+model;old=ORIGINAL_DIRECTORY(ds);receipt=ROOT/'jobs'/f'42-window4m-score-{ds}-{tag}'/'receipt.json';prior=read(receipt)
    qp=out/(model+'-qualification.json')
    if prior['status']=='complete' and (old/(tag+'.json')).exists():
        os.link(old/(tag+'.json'),out/(tag+'.json'));result=dict(scientific_status='complete',disposition='reuse_original_complete_profile',profile=bind(out/(tag+'.json')))
    elif not qp.exists() or read(qp)['status']!='passed':
        result=dict(scientific_status='unresolved',reason='Real-data qualification did not pass; no production score attempted.')
    else:
        assert prior['status']=='failed' and not (old/(tag+'.json')).exists();cost=read(old/(tag+'-cost.json'))
        assert cost['status']=='resource_limited' and cost['bound_seconds']==1800
        with execution():evaluation.score(ds,population,model)
        result=dict(scientific_status='complete',disposition='separate_identity_cache_execution_after_original_cost_failure',profile=bind(out/(tag+'.json')))
    immutable(out/(tag+'-attempt.json'),dict(status='complete',registration=bind(REG),scientific_registration=bind(study.REG),dataset=ds,population=population,model=model,prior_attempt=bind(receipt),unchanged_score_bound_seconds=1800,**result,completed_utc=now()))


def compare(ds,population):
    registry()
    with execution():evaluation.compare(ds,population)


def density(ds):
    registry()
    with execution():evaluation.density(ds)


def register():
    from .scheduler_v3 import admission_lock,campaign_disk_used
    from .operational import contract
    assert not REG.exists();parent=study.registry();diagnostic=ROOT/'hierarchy/monet/window-rank-cost-diagnostic-v1/complete.json';assert read(diagnostic)['status']=='complete'
    paths=list(dict.fromkeys([__file__,cached.__file__,*[b['path'] for b in parent['sources']]]));witnesses={};projections={};jobs=[]
    def need(path,status='complete'):return dict(path=str(path),**({} if status is None else dict(status=status)))
    def draft(action,ds='shared',args=(),seconds=180,memory=12,disk=.002,outputs=(),deps=()):
        jid='47-window-reference-cache-'+action+'-'+ds+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=jid,action=action,dataset=ds,args=list(args),seconds=seconds,threads=2,memory=memory,disk=disk,gpu=False,outputs=list(map(str,outputs)),dependencies=list(deps)))
        return ROOT/'jobs'/jid/'receipt.json'
    draft('qualify',seconds=180,memory=2,outputs=[QUAL])
    for ds in ('openalex','monet'):
        old=ORIGINAL_DIRECTORY(ds);out=directory(ds);a=np.load(checked(read(old/'projection-d2.json')['arrays']));cal=np.arange(4096,5120)
        witnesses[ds]=[int(cal[np.flatnonzero(a['query_owner'][cal]==c)[0]]) for c in range(16)]
        projections[ds]=[bind(old/f'projection-d{d}.json') for d in (2,3)]
        draft('prepare',ds,seconds=120,memory=4,disk=.006,outputs=[out/'execution-prepare.json'],deps=[need(QUAL,'passed')]);attempts={pop:[] for pop in study.POPULATIONS[1:]}
        for model in (*study.D2,*study.D3):
            qualify_receipt=draft('qualify_real',ds,[model],seconds=900,outputs=[out/(model+'-qualification.json')],deps=[need(out/'execution-prepare.json')])
            for pop in study.POPULATIONS[1:]:
                old_receipt=ROOT/'jobs'/f'42-window4m-score-{ds}-{pop}-{model}'/'receipt.json'
                attempts[pop].append(draft('attempt',ds,[pop,model],seconds=1800,disk=.004,outputs=[out/(pop+'-'+model+'-attempt.json')],deps=[need(out/'execution-prepare.json'),need(qualify_receipt,None),need(old_receipt,None)]))
        for pop in study.POPULATIONS[1:]:draft('compare',ds,[pop],seconds=240,memory=6,disk=.003,outputs=[out/(pop+'-contrasts.json')],deps=[need(out/'execution-prepare.json'),*[need(p,None) for p in attempts[pop]]])
        draft('density',ds,seconds=300,memory=6,disk=.003,outputs=[out/'density-contrasts.json'],deps=[need(out/(p+'-contrasts.json')) for p in study.POPULATIONS[1:]])
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[]
        for p in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(p)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
        peak=actual+sum(j['disk_gib'] for j in pending)+sum(j['disk'] for j in jobs)+.02+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60
        assert shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        old_scores=[j for j in pending if j['id'].startswith('42-window4m-score-')]
        qualifications=[j for j in jobs if j['action']=='qualify_real'];scores=[j for j in jobs if j['action']=='attempt']
        parallel=[*old_scores,*qualifications,*scores];assert all(j['threads']==2 and not j['gpu'] and j.get('memory_gib',j.get('memory'))==12 for j in parallel)
        serial=sum(j['seconds']+20 for j in [*pending,*jobs] if j not in parallel)
        schedule=serial+math.ceil(len(old_scores)/4)*1820+math.ceil(len(qualifications)/4)*920+math.ceil(len(scores)/4)*1820
        assert datetime.now(timezone.utc).timestamp()+schedule<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),parent=bind(study.REG),sources=[bind(p) for p in paths],cost_diagnostic=bind(diagnostic),projections=projections,calibration_witness_positions=witnesses,
            hypothesis='H14D attributes the nearly constant16/256querycost to65 repeated reference uniqueness checks plus repeated sorts. One immutable owned reference-ID sort/uniqueness proof and set hash per scoring call can remove repeated validation work without changing ranks or scientific gates.',
            implementation='Private FunctionType clones preserve original tree,metric,truth-validation andowner-assembly bytecode. A private NumPy proxy caches only unique/sort/stableargsort on the exact owned read-only reference-ID array and its sorted sethash; other arrays/operations delegate unchanged. No global monkeypatch, numerical precision, eligibility, tree, source-target, denominator or arithmetic change.',
            qualification='12synthetic2D/3D random/duplicate/tiedcurrent/fixedtargetcases; every numericalarray equalsoriginal, independenttop15oracle, reversed/duplicatequeries,selfexclusion/zerocoverage. Rejectinvalidreferencehash/duplicateIDs; ownedimmutablearrays. Thenbothdatasets/all6models/bothtargetdefinitions comparefull4Mreferences onfirstcalibrationqueryperowner beforeproduction.',
            roles='Exactly originalH14fixed1024exposeddensitydevelopment families, source truth andcoordinates. Calibrationwitnesschosenbyowneridentityonly before outcomes. No newdata,fits,replication,confirmation orreserve.',
            gates=parent['gates'],score_seconds=1800,promotion='Not assessed',
            stopping='Originalfailedcostgates/costs stayimmutable. Newproductionkeepssame1800sboundand4*cal256*1024/256+60forecast. Oneattemptpernewcell; qualificationfailure blocksitsproductiononly; completedoriginalprofiles reused. No parameter/role/gate/boundchanges. Missingcomparisons unresolved.',
            forecasts=dict(**bounds,new_stage_disk_reservations_gib=sum(j['disk'] for j in jobs),new_retained_gib_bound=sum(j['disk'] for j in jobs)+.02,actual_storage_gib=actual,
                prospective_storage_with_all_reservations_and_closeout_gib=peak,serial_other_plus_four_worker_oldscore_qualification_newscore_phases_seconds=schedule,
                scope='Allnon-score/nonqualificationwork serialized, separatefourworkerwaves forold/newscoreandrealqualification,12CPU/48GiBperwave. Fullunfinishedbounds/physicalbytes/closeout;actualruntimeguardsremain.'),stages=jobs))
        for d in jobs:
            args=[] if d['dataset']=='shared' else [d['dataset'],*d['args']]
            j=spec(d['id'],MODULE+'.window_reference_cache_execution',[d['action'],*args],threads=2,memory=d['memory'],seconds=d['seconds'],disk=d['disk'],outputs=d['outputs'],card='U8',experiment=EXPERIMENT,registration=REG,sources=paths)
            j['research_phase']='larger_followup';enqueue(j,[need(ENROLLED),*d['dependencies']])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[j['id'] for j in jobs],forecast=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
