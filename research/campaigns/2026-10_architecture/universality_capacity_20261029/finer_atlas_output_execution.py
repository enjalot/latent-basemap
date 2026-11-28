"""Metadata-only serialization repair and recovery of completed score arrays."""
from .common import *
from . import finer_atlas as study,finer_atlas_evaluate as evaluation,capacity_dimension
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used,alive
from .operational import contract
from contextlib import contextmanager
import numpy as np
import sys,time,math,shutil

REG=ROOT/'registrations/hierarchy-finer-atlas-output-execution-v2.json'
QUAL=ROOT/'reports/hierarchy-finer-atlas-output-qualification-v2.json'
ENROLLED=ROOT/'audits/hierarchy-finer-atlas-output-enrollment-v2.json'
EXPERIMENT='UC-B2-H18-output-execution-v2'
CLOSURE=ROOT/'audits/finer-atlas-output-closure-v1.json'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r

def scalars(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:scalars(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [scalars(v) for v in value]
    return value

@contextmanager
def execution():
    original=evaluation.immutable
    def record(path,value):original(path,dict(scalars(value),execution_registration=bind(REG),metadata_numpy_scalars_encoded_as_native=True))
    evaluation.immutable=record
    try:yield
    finally:evaluation.immutable=original


def qualify():
    r=registry();assert read(study.QUAL)['status']=='passed'
    for label in range(64):
        payload={'fine_owner_descriptive_only':[dict(owner=np.uint8(label),queries=np.int64(16),coverage_mean=np.float64(.5),recall_mean=[.25,.5,.75])], 'passed':np.bool_(True)}
        normalized=scalars(payload);decoded=json.loads(json.dumps(normalized,allow_nan=False));assert decoded=={'fine_owner_descriptive_only':[dict(owner=label,queries=16,coverage_mean=.5,recall_mean=[.25,.5,.75])], 'passed':True}
        assert isinstance(payload['fine_owner_descriptive_only'][0]['owner'],np.uint8)
    value=np.arange(16,dtype=np.float32);assert scalars({'untouched':value})['untouched'] is value
    before=evaluation.immutable
    with execution():assert evaluation.immutable is not before
    assert evaluation.immutable is before
    immutable(QUAL,dict(status='passed',registration=bind(REG),native_json_roundtrip_all64owners=True,recursive_scalar_conversion_only=True,numerical_arrays_untouched=True,private_namespace_restored=True,inherited_numerical_qualification=bind(study.QUAL),completed_utc=now()))


def recover(ds,pop,model,record):
    start=time.monotonic();r,out,pre,role,state,old=evaluation.metadata(ds);tag=pop+'-'+model;npz=checked(record['partial_arrays']);v=dict(np.load(npz));positions=role['selected_positions'];n=study.SMALL if pop=='1000000' else study.LARGE
    assert Path(npz)==out/(tag+'.npz') and not (out/(tag+'.json')).exists()
    receipt=read(checked(record['failed_receipt']));log=checked(record['traceback']).read_text()
    assert receipt['status']=='failed' and 'TypeError: Object of type uint8 is not JSON serializable' in log
    assert 'finer_atlas_evaluate.py", line 131, in score' in log
    assert np.array_equal(v['query_ids'],role['query_ids'][positions]) and np.array_equal(v['query_families'],role['query_families'][positions])
    assert np.array_equal(v['fine_owner'],state['query_owner'][positions]) and np.array_equal(v['query_owner'],v['fine_owner']//4)
    expected={};evaluation.add_metadata(expected,role,positions,old)
    for k,a in expected.items():assert np.array_equal(v[k],a),k
    assert np.array_equal(v['inverse_budget'],evaluation.profiles.inverse_budgets(v));assert np.isfinite(v['top15_source_distance_excess']).all()
    tk='small_truth' if pop=='1000000' else 'fixed_truth' if pop.endswith('fixed1000000') else 'current_truth';tp=checked(r['inputs'][ds][tk]);tr=evaluation.observed_training.load_truth(tp.parent);use=evaluation.canonical_subtruth(tr,positions,role['query_ids'][positions])
    for k in ('offsets','ids','weights'):assert np.array_equal(v['truth_'+k],use[k]),k
    baseline=read(checked(r['inputs'][ds]['baseline_profiles'][pop][model]));bv=dict(np.load(checked(baseline['per_query'])));evaluation.pair(bv,v,same_coverage=False)
    assert np.all(v['coverage']<=bv['coverage']+1e-12);assert np.all(v['eligible_reference_count']<=bv['eligible_reference_count']);assert np.allclose(v['excluded_mass'][:,None]+v['eligible_but_missed']+v['recall'],1,atol=1e-12,rtol=0)
    cost=read(checked(record['cost']));assert cost['status']=='admitted' and cost['independent_calibration_oracle']['exact_all_target_ranks']
    kind=study.branch(model);projection=r['inputs'][ds]['root_projection'] if kind=='root' else bind(out/f'projection-{kind}.json');pr=read(checked(projection));arrays=np.load(checked(pr['arrays']));key='global' if kind=='root' else 'bary' if model in ('local_anchor_overview','local_bary','d3_barycenter') else 'attraction';rm=arrays['reference_'+key][:n];ro=state['reference_owner'][:n];density=[]
    for label in range(64):
        z=np.asarray(rm[ro==label],np.float64);_,counts=np.unique(z,axis=0,return_counts=True);assert len(z)>15
        density.append(dict(window=label,parent=label//4,rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    fine=[dict(owner=int(i),queries=int(np.sum(v['fine_owner']==i)),recall_mean=v['recall'][v['fine_owner']==i].mean(0).tolist(),coverage_mean=float(v['coverage'][v['fine_owner']==i].mean())) for i in np.unique(v['fine_owner'])]
    evaluation.immutable(out/(tag+'.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=pop,model=model,queries=len(positions),references=n,projection=projection,per_query=record['partial_arrays'],truth_manifest=bind(tp),groups=evaluation.groups(v),density=density,fine_owner_descriptive_only=fine,calibration_oracle=cost['independent_calibration_oracle'],rank_seconds=None,new_rank_seconds=0,
        recovery=dict(failed_attempt=record['failed_receipt'],traceback=record['traceback'],original_cost=record['cost'],arrays_recomputed=False,original_rank_timer_unavailable=True,source_pca_counter_unavailable=True),
        validity='Original completeNPZ was saved afterallscore/source/identity assertions. Terminaltraceback provesonlyfinalmetadata serializationfailed. Exactpartialhash,roles,source targets,coverage,denominators,inversebudgets andcohorts rechecked. Originalfullreferencecalibrationoracle passed.',
        mechanism='Same registered64owner maps andcompletequalityarrays; no numericalreranking,retuning ornewsource outcomes.',utility='Alloriginalsufficientstatistics preserved; density/conditional summaries reconstructed bysamefunctions. Originalstandalone ranktimernotretained; fullworkercharge staysinthefailedreceipt.',uncertainty='Same1024exposedfamilies andconditionalfixedfitintervals; noconfirmation.',promotion='Not assessed',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    assert bind(npz)==record['partial_arrays']
    evaluation.immutable(out/(tag+'-attempt.json'),dict(status='complete',scientific_status='complete',registration=bind(study.REG),profile=bind(out/(tag+'.json')),recovered_original_failed_attempt=record['failed_receipt'],completed_utc=now()))


def attempt(ds,pop,model):
    r=registry();assert read(QUAL)['status']=='passed';key=ds+'/'+pop+'/'+model;row=r['cells'][key]
    with execution():
        if row['mode']=='recover_saved_arrays':recover(ds,pop,model,row)
        else:
            assert row['mode']=='execute_previously_unstarted';assert read(checked(row['retired_queue']))['spec']==row['original_spec'];evaluation.attempt(ds,pop,model)


def compare(ds,pop):
    registry();assert read(QUAL)['status']=='passed'
    with execution():evaluation.compare(ds,pop)


def density(ds):
    registry();assert read(QUAL)['status']=='passed'
    with execution():evaluation.density(ds)


def register():
    assert not REG.exists();parent=study.registry();closure=read(CLOSURE);assert closure['status']=='complete';cells={};jobs=[]
    paths=list(dict.fromkeys([str(__file__),*[b['path'] for b in parent['sources']]]))
    def need(p,status='complete'):return dict(path=str(p),**({} if status is None else dict(status=status)))
    def draft(action,ds='shared',args=(),seconds=180,memory=6,disk=.004,outputs=(),deps=()):
        jid='50-finer-output-'+action+'-'+ds+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=jid,action=action,dataset=ds,args=list(args),seconds=seconds,threads=2,memory=memory,disk=disk,gpu=False,outputs=list(map(str,outputs)),dependencies=list(deps)))
        return ROOT/'jobs'/jid/'receipt.json'
    draft('qualify',seconds=120,memory=2,disk=.002,outputs=[QUAL])
    for ds in ('openalex','monet'):
        out=study.directory(ds)
        for pop in study.POPULATIONS:
            attempts=[]
            for model in study.MODELS:
                d=next(v for v in parent['stages'] if v['action']=='attempt' and v['dataset']==ds and v['args']==[pop,model]);jp=ROOT/'specs'/(d['id']+'.job.json');receipt=ROOT/'jobs'/d['id']/'receipt.json';tag=pop+'-'+model
                if receipt.exists():
                    v=read(receipt);assert v['status']=='failed';log=Path(v['log']);assert 'TypeError: Object of type uint8 is not JSON serializable' in log.read_text()
                    assert not (out/(tag+'.json')).exists();cells[ds+'/'+pop+'/'+model]=dict(mode='recover_saved_arrays',failed_receipt=bind(receipt),traceback=bind(log),partial_arrays=bind(out/(tag+'.npz')),cost=bind(out/(tag+'-cost.json')),original_spec=bind(jp));seconds=300
                else:
                    rq=ROOT/'retired-queue'/(d['id']+'.json');assert rq.exists();assert not (out/(tag+'.npz')).exists();cells[ds+'/'+pop+'/'+model]=dict(mode='execute_previously_unstarted',retired_queue=bind(rq),original_spec=bind(jp));seconds=d['seconds']
                attempts.append(draft('attempt',ds,[pop,model],seconds=seconds,memory=12,outputs=[out/(tag+'-attempt.json')],deps=[need(QUAL,'passed'),*d['dependencies']]))
            draft('compare',ds,[pop],seconds=300,outputs=[out/(pop+'-contrasts.json')],deps=[need(QUAL,'passed'),*[need(p,None) for p in attempts]])
        draft('density',ds,seconds=300,outputs=[out/'density-contrasts.json'],deps=[need(out/(p+'-contrasts.json')) for p in study.POPULATIONS])
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[]
        for p in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(p)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
        newdisk=sum(j['disk'] for j in jobs)+.015;peak=actual+sum(j['disk_gib'] for j in pending)+newdisk+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60;assert shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        scores=[j for j in jobs if j['action']=='attempt'];serial=sum(j['seconds']+20 for j in [*pending,*jobs] if j not in scores);schedule=serial+sum(math.ceil(sum(j['seconds']==bound for j in scores)/4)*(bound+20) for bound in (300,600,1800))
        assert datetime.now(timezone.utc).timestamp()+schedule<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),parent=bind(study.REG),campaign=bind(ROOT/'operational-contract-v2.json'),retirement=bind(CLOSURE),sources=[bind(p) for p in paths],cells=cells,
            diagnosis='fine_owner_descriptive_only.owner is NumPyuint8; JSONfailsafterallscore/source/identityassertions andcompleteNPZsave. Sixrootprofiles completednumericallybutmanifestwritefailed. Originalfailedreceipts remainfailed.',
            change='Privateworker-scoped immutable wrapper recursivelyconverts NumPyscalars tonativePython scalars only. Originalnumericalbytecode/source remainsimmutable. Reconstructsixfailedprofilemanifests fromhash-frozencompletearrays, retainedoracle/costrecords andsame summary/densitycode; zero newranks. Thirtypreviouslyunstarted profiles retainoriginalgates/bounds andfirstevaluation undernewexecutionidentity.',
            recovery_limits='Originalstandalone ranktimer/sourcePCAcounter unavailable forrecoveredcells, explicitlynull/undisclosed. Fulloriginalworker cost charged. No datafiltering/partialqueryselection/recomputedsource distances; verifywholeNPZidentities/truth/coverage/inverse/cohorts.',
            scientific_controls='SameH18 maps, source/queryroles,36qualitycells, originalgates/uncertainty andallcontrasts. No scientificchange orreplication.',
            stopping='One bounded recovery ororiginalbound attempt percell. Newfailedqualification/score staysunresolved; noautomaticretryorboundchange. Original38unstartedscore/descendantqueueentries retainedasretiredmetadata; GPU/fits/movement/performancecontinueindependently.',
            forecasts=dict(**bounds,new_retained_gib_bound=newdisk,actual_storage_gib=actual,prospective_storage_with_all_reservations_and_closeout_gib=peak,serial_pending_plus_four_worker_score_phases_seconds=schedule),stages=jobs))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])+d['args'];j=spec(d['id'],MODULE+'.finer_atlas_output_execution',args,threads=2,memory=d['memory'],seconds=d['seconds'],disk=d['disk'],outputs=d['outputs'],card='U8',experiment=EXPERIMENT,registration=REG,sources=paths)
            j['research_phase']='larger_followup';enqueue(j,[need(ENROLLED),*d['dependencies']])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[j['id'] for j in jobs],forecast=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
