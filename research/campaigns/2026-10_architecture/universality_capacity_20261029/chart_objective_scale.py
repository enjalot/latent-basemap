"""H42: registered loss-scale and contraction diagnostic after H41 exposure."""
from .common import *
from . import chart_neighbor_objective as prior,chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec,enqueue
from experiments.universality_capacity_20261028 import profiles
import numpy as np
import sys
import time

REG=ROOT/'registrations/hierarchy-chart-objective-scale-v1.json'
QUAL=ROOT/'reports/hierarchy-chart-objective-scale-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-chart-objective-scale-enrollment-v1.json'
EXPERIMENT='UC-B2-H42-chart-objective-scale-v1'


def directory(ds):return ROOT/'hierarchy'/ds/'chart-objective-scale-v1'
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def entropy(q):
    q=np.asarray(q,np.float64);assert np.all((q>=0)&(q<=1));v=np.zeros_like(q)
    for p in (q,1-q):
        ix=p>0;v[ix]-=p[ix]*np.log(p[ix])
    return v


def crossover(base_mse,base_bce,constant_mse):
    denominator=base_bce-math_log2
    return (constant_mse-base_mse)/denominator if denominator>0 else None


math_log2=float(np.log(2.))


def qualify():
    registry();rng=np.random.default_rng(30103142)
    assert np.array_equal(entropy([0,1]),np.zeros(2)) and entropy([.5])[0]==math_log2
    q=np.linspace(0,1,101);constant=np.logaddexp(0,np.zeros_like(q))-q*0
    assert np.array_equal(constant,np.full_like(q,math_log2)) and np.all(entropy(q)<=constant)
    threshold=crossover(.1,10.,1.)
    assert threshold>0 and abs(.1+threshold*10.-(1.+threshold*math_log2))<1e-12
    assert .1+threshold/2*10.<1.+threshold/2*math_log2
    assert .1+threshold*2*10.>1.+threshold*2*math_log2
    checks=[]
    for dim in (2,3):
        z=rng.integers(-20,21,size=(512,dim)).astype(np.float64);z[:32]=0;ids=rng.permutation(512)
        for s in (.25,.5,2.,4.):
            center=np.full(dim,3.);other=center+s*(z-center)
            for i in (0,31,32,511):
                a=np.square(z-z[i]).sum(1);b=np.square(other-other[i]).sum(1)
                assert np.array_equal(b,s*s*a) and np.array_equal(np.lexsort((ids,a)),np.lexsort((ids,b)))
            checks.append(dict(dimensions=dim,scale=s,exact_squared_distance_scaling_and_tied_order=True))
    immutable(QUAL,dict(status='passed',registration=bind(REG),constant_BCE_independent_of_teacher_target=True,entropy_lower_bound=True,crossover_exact=True,uniform_scale_fixtures=checks,
        interpretation='General positive uniformscale preserves withinparent Euclideanorder algebraically; finiteprecisioncast ofanewphysicalmap isnotexecutedhere.',completed_utc=now()))


def run(ds):
    start=time.monotonic();r=registry();out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    if not QUAL.exists() or read(QUAL)['status']!='passed':immutable(out/'diagnostic.json',dict(status='complete',scientific_status='unresolved',reason='Qualification unavailable',registration=bind(REG),completed_utc=now()));return
    inp=r['inputs'][ds];oldfit=read(checked(inp['baseline_fit']));newfit=read(checked(inp['candidate_fit']))
    target=np.load(checked(read(checked(inp['targets']))['targets']));owner,y=target['owner'],target['d3'].astype(np.float64)
    norm=np.load(checked(oldfit['normalization']));mean,scale=norm['mean'],norm['scale']
    bank=np.load(checked(read(checked(inp['pair_targets']))['arrays']));probability=bank['teacher_probability'];records=[];centers=[]
    for i in range(16):
        ix=np.flatnonzero(owner==i);center=y[ix].mean(0);centers.append(center)
        constant_mse=float(np.square((y[ix]-center)/scale[i]).mean())
        bm=float(np.mean(oldfit['training_normalized_mse_per_owner_axis'][i]));nm=float(np.mean(newfit['training_normalized_mse_per_owner_axis'][i]))
        b=newfit['baseline_pair_diagnostics'][i];n=newfit['training_pair_diagnostics'][i];assert b['owner']==n['owner']==i
        floor=float(entropy(probability[ix]).mean());bb=b['BCE_mean'];nb=n['BCE_mean'];coef=.01
        records.append(dict(owner=i,training_rows=len(ix),baseline_MSE=bm,candidate_MSE=nm,best_constant_MSE=constant_mse,
            baseline_BCE=bb,candidate_BCE=nb,constant_BCE=math_log2,teacher_entropy_lower_bound=floor,
            baseline_combined=bm+coef*bb,candidate_combined=nm+coef*nb,constant_combined=constant_mse+coef*math_log2,
            constant_preferred_to_baseline=constant_mse+coef*math_log2<bm+coef*bb,
            constant_baseline_crossover_coefficient=crossover(bm,bb,constant_mse),
            baseline_positive_closer_fraction=b['student_positive_closer_fraction'],candidate_positive_closer_fraction=n['student_positive_closer_fraction']))
    fields=['baseline_MSE','candidate_MSE','best_constant_MSE','baseline_BCE','candidate_BCE','constant_BCE','teacher_entropy_lower_bound','baseline_combined','candidate_combined','constant_combined','baseline_positive_closer_fraction','candidate_positive_closer_fraction']
    equal={k:float(np.mean([v[k] for v in records])) for k in fields};equal['constant_baseline_crossover_coefficient']=crossover(equal['baseline_MSE'],equal['baseline_BCE'],equal['best_constant_MSE'])
    equal['constant_preferred_to_baseline_parents']=sum(v['constant_preferred_to_baseline'] for v in records)
    density={k:read(checked(inp[k+'_profile']))['density'] for k in ('baseline','candidate','teacher')};spread=[];ratios=[]
    for i in range(16):
        cells={k:next(v for v in rows if v['window']==i) for k,rows in density.items()}
        assert len({v['rows'] for v in cells.values()})==1 and all(v['rms_radius']>0 for v in cells.values())
        ratio=cells['candidate']['rms_radius']/cells['baseline']['rms_radius'];ratios.append(ratio)
        spread.append(dict(owner=i,reference_rows=cells['baseline']['rows'],rms_radius={k:v['rms_radius'] for k,v in cells.items()},
            candidate_over_baseline_radius=ratio,candidate_over_teacher_radius=cells['candidate']['rms_radius']/cells['teacher']['rms_radius'],collisions={k:v['collision_rows'] for k,v in cells.items()}))
    pre=read(checked(inp['support_prepare']));role=np.load(checked(pre['roles']));selected=role['selected_positions'];families=role['query_families'][selected]
    qo=np.load(checked(read(checked(inp['root_projection']))['arrays']))['query_owner'][selected]
    baseline=np.load(checked(inp['baseline_queries']))['queries_d3'][selected].astype(np.float64)
    candidate=np.load(checked(read(checked(inp['candidate_projection']))['arrays']))['queries_d3'][selected].astype(np.float64)
    teacher=np.load(checked(read(checked(inp['teacher_projection']))['arrays']))['queries_dense'][selected].astype(np.float64)
    center=np.asarray(centers)[qo];ratio=np.asarray(ratios)[qo];shrunken=center+ratio[:,None]*(baseline-center)
    values=np.c_[np.square((baseline-teacher)/scale[qo]).mean(1),np.square((candidate-teacher)/scale[qo]).mean(1),np.square((shrunken-teacher)/scale[qo]).mean(1)]
    path=out/'queries.npz';np.savez_compressed(path,query_ids=role['query_ids'][selected],families=families,owner=qo,features=values,matched_uniform_query_coordinates=shrunken,training_teacher_centers=np.asarray(centers),reference_radius_ratios=np.asarray(ratios))
    immutable(out/'diagnostic.json',dict(status='complete',scientific_status='complete',registration=bind(REG),dataset=ds,
        training_per_parent=records,training_equal_parent_mean=equal,reference_spread=spread,query_features=['baseline_MSE','candidate_MSE','matched_uniform_contraction_MSE'],
        query_mean_intervals=profiles.mean_intervals(values,families),candidate_minus_matched_uniform=profiles.mean_intervals((values[:,1]-values[:,2])[:,None],families),query_arrays=bind(path),
        uniform_control='Usecandidate/baseline1MreferenceRMS ratio separatelyperparent; centerontrainingteachercentroid. Applyonepositiveuniformscale toentireH25parentfunction. ItswithinparentEuclideanranks arealgebraicallyunchanged. Onlyquerycoordinates/MSEcomputed; no newFP32fullmap/profilereplay orplacementmethod proposed.',
        validity='Existingfulltraining summaries/pairbanks/normalization andmatched1Mreferenceprofiles, exactquery/familyrole. ConstantMSEcomputedfromall737856traininglabels. Alloriginalqualitygatesunchanged.',
        loss_precision_scope='Fulltrainingbank FP64public-coordinate diagnostic usingstoredfloat32teacherprobabilities, notexactlytheoptimizedFP32minibatchobjective orlastbatchloss.',
        mechanism='Post-exposure loss-scale/contraction diagnosis. Constantobjective preference canexplainan incentive butdoesnot proveoptimizerpath orunique cause. Uniformcontractionalone cannotexplainwithinparent qualityloss; changedrelativegeometry/order mustalso matter.',
        uncertainty='Fullfixedtrainingbank descriptives; query intervals conditionalonfixedexposedfamilies. Outcome-matchedradiuscontrol isexploratory, notconfirmation ornewmodelselection.',promotion='Not assessed',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def stages():
    jobs=[dict(id='80-chart-objective-scale-00-qualify',action='qualify',dataset='shared',seconds=90,threads=2,memory=4,disk=.001,gpu=False,fit=False,outputs=[str(QUAL)],dependencies=[])]
    for ds in ('openalex','monet'):
        jobs.append(dict(id='80-chart-objective-scale-01-run-'+ds,action='run',dataset=ds,seconds=180,threads=2,memory=8,disk=.003,gpu=False,fit=False,outputs=[str(directory(ds)/'diagnostic.json')],dependencies=[dict(path=str(ROOT/'jobs'/jobs[0]['id']/'receipt.json'))]))
    return jobs


def draft():
    p=read(prior.REG);inputs={}
    for ds in ('openalex','monet'):
        folder=prior.cell_dir(ds);inputs[ds]=dict(baseline_fit=p['baseline_fits'][ds],candidate_fit=bind(folder/'fit-d3.json'),targets=p['targets'][ds],pair_targets=bind(prior.directory(ds)/'pair-targets.json'),
            baseline_profile=p['baseline_profiles'][ds],candidate_profile=bind(folder/'d3-profile.json'),teacher_profile=p['inputs'][ds]['baseline_profiles']['d3'],
            baseline_queries=p['retained_baseline_queries'][ds],candidate_projection=bind(folder/'projection.json'),teacher_projection=p['inputs'][ds]['teacher_projection_d3'],
            support_prepare=p['inputs'][ds]['support_prepare'],root_projection=p['inputs'][ds]['root_projection'])
        for b in inputs[ds].values():checked(b)
    paths=list(dict.fromkeys([__file__,budgets.__file__,*[b['path'] for b in p['sources']]]));return inputs,paths,stages()


def register():
    assert not REG.exists();inputs,paths,jobs=draft();review=ROOT/'audits/chart-objective-scale-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    with admission_lock(ROOT):
        f=budgets.forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=inputs,stages=jobs,forecasts=f,prospective_review=bind(review),
            trigger='H41exposeddevelopmentresult: trainingpairBCEfalls sharply, coordinateMSErises andsourcequalityfalls inbothdatasets. Candidate1MreferenceRMS shrinks. Thisnewdiagnostic isexplicitlypost-exposure, notretroactiveH41gate.',
            hypothesis='Thefixed.01pairloss maypreferconfidence reductionbycontraction overtheH25geometry. Diagnoseunits andananalyticalconstantlimit beforeanychangedtrainingrecipe.',
            readouts='Perparent/full equalparentMSE,BCE,teacherentropylowerbound,combinedobjective andcoefficientwhereconstanttiesH25; candidate/baseline/teacherRMS+collisions; originaltrainingpairorderingfractions. PerparentRMS-matchedpositiveuniformcontraction ofH25 changescoordinateerror butcannotchangeEuclideanneighborordering; compareitsqueryMSE withcandidate underconditionalfamilyintervals.',
            control_scope='ConstantcenteroptimizestrainingMSE analytically; constantBCE=log2 foranyteacherprobability. No newtrainedmodel. Uniformscale usesexposedcandidateRMS byregisteredrule, posthocmechanismonly; no fullnewFP32maporqualityprofileclaim. Contractionalone isnotidentified asqualityloss cause.',
            roles='Existing737856teacherlabels/twopairbanks/1Mreferenceprofiles/1024exposedqueries only. No confirmation,reserve,newdraw,sourcegraph/newrelationshipcollection orGPU.',
            stopping='ThreeboundedCPUstages:90squalification and180seachdataset,2threads,4/8GiBRAM,.001/.003GiBoutputs. No fit/weightadjustment orunchangedretry. Failedchecks remainunresolved.',
            gates='Noneadded: numericalvalidity anddescriptive/exploratorymechanism; allH41gates unchanged. A subsequentloss-scale intervention requiresnewidentity/fullforecast beforeexecution.',promotion='Not assessed'))
        for d in jobs:
            j=spec(d['id'],MODULE+'.chart_objective_scale',[d['action']]+([] if d['dataset']=='shared' else [d['dataset']]),threads=2,memory=d['memory'],seconds=d['seconds'],disk=d['disk'],outputs=d['outputs'],card='U4',experiment=EXPERIMENT,registration=REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']=20
            enqueue(j,[dict(path=str(ENROLLED),status='complete'),*d['dependencies']])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(REG),forecast=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
