"""H21D execution-v2: correct count-mass versus coverage-fraction identity."""
from .common import *
from . import chart_projector as parent,capacity_dimension
from .window_population_evaluate import pair
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
from experiments.universality_capacity_20261028 import profiles
import numpy as np
import sys,time,shutil

REG=ROOT/'registrations/hierarchy-chart-projector-diagnostic-v2.json'
QUAL=ROOT/'reports/hierarchy-chart-projector-diagnostic-qualification-v2.json'
ENROLLED=ROOT/'audits/hierarchy-chart-projector-diagnostic-enrollment-v2.json'
EXPERIMENT='UC-B2-H21D-neighborhood-error-execution-v2'


def directory(ds):return ROOT/'hierarchy'/ds/'chart-projector-diagnostic-v2'
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def distance_distortion(tq,sq,tt,st,tr,sr,weights):
    """Per-query weighted RMS error in target distance / own-map15 radius."""
    td=np.linalg.norm(tt-tq[:,None,:],axis=2);sd=np.linalg.norm(st-sq[:,None,:],axis=2);mass=weights.sum(1);valid=(tr>0)&(sr>0)&(mass>0);result=np.zeros(len(tq),np.float64)
    delta=sd[valid]/sr[valid,None]-td[valid]/tr[valid,None];result[valid]=np.sqrt(np.sum(weights[valid]*delta*delta,axis=1)/mass[valid]);return result,valid


def qualify():
    registry();q=np.array([[0.,0.],[1.,2.]]);t=np.array([[[1.,0.],[0.,2.],[8.,3.]],[[2.,2.],[1.,5.],[10.,9.]]]);rad=np.array([1.,2.]);w=np.array([[.25,.75,0.],[.6,.4,0.]])
    rotation=np.array([[0.,-1.],[1.,0.]]);sq=2.5*q@rotation+np.array([6.,-3.]);st=2.5*t@rotation+np.array([6.,-3.]);a,valid=distance_distortion(q,sq,t,st,rad,rad*2.5,w);assert valid.all() and np.allclose(a,0,rtol=0,atol=1e-12)
    scaled,scaled_valid=distance_distortion(q,sq,t,st,rad,rad*2.5,15*w);assert np.array_equal(valid,scaled_valid) and np.allclose(scaled,a,rtol=0,atol=1e-12);assert np.array_equal((15*w).sum(1)/15,w.sum(1))
    changed=t.copy();changed[0,0]=[3.,0.];changed[1,2]=[-99.,-99.];b,valid=distance_distortion(q,q,t,changed,rad,rad,w);assert np.array_equal(b,np.array([1.,0.]))
    c,valid=distance_distortion(q,q,t,changed,np.array([0.,2.]),rad,np.array([[.25,.75,0.],[0.,0.,0.]]));assert not valid.any() and np.array_equal(c,np.zeros(2))
    immutable(QUAL,dict(status='passed',registration=bind(REG),similarity_transform_invariant=True,weight_unit_scale_invariant_and_k15_fraction_identity=True,weighted_hand_computed_error_exact=True,excluded_targets_zero_weight=True,zero_radius_and_coverage_explicitly_masked=True,completed_utc=now()))


def run(ds):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';inp=r['inputs'][ds];out=directory(ds);out.mkdir(parents=True,exist_ok=True);parentreg=read(checked(r['parent']));pinput=parentreg['inputs'][ds];pre=read(checked(pinput['support_prepare']));role=np.load(checked(pre['roles']));selected=role['selected_positions'];families=role['query_families'][selected];rp=np.load(checked(read(checked(pinput['root_projection']))['arrays']));qo=rp['query_owner'][selected];ro=rp['reference_owner'][:1000000];ri=np.asarray(role['reference_ids'][:1000000],np.int64);order=np.argsort(ri,kind='stable');student=np.load(checked(read(checked(inp['projection']))['arrays']));rows=[]
    for dim in (2,3):
        fit=read(checked(inp[f'fit_d{dim}']));norm=np.load(checked(fit['normalization']));teacher=np.load(checked(read(checked(pinput[f'teacher_projection_d{dim}']))['arrays']));tv=dict(np.load(checked(read(checked(pinput['baseline_profiles'][f'd{dim}']))['per_query'])));sv=dict(np.load(checked(read(checked(inp[f'profile_d{dim}']))['per_query'])));pair(tv,sv);assert np.array_equal(tv['query_ids'],role['query_ids'][selected]);tq,sq=teacher['queries_dense'][selected].astype(np.float64),student[f'queries_d{dim}'][selected].astype(np.float64);tm,sm=teacher['reference_dense'][:1000000],student[f'reference_d{dim}'];train=np.asarray(fit['training_normalized_mse_per_owner_axis']).mean(1);mse=np.square((sq-tq)/norm['scale'][qo]).mean(1);err=np.linalg.norm(sq-tq,axis=1);tr=np.sqrt(tv['map_top15_distance_squared'][:,-1]);sr=np.sqrt(sv['map_top15_distance_squared'][:,-1]);fidelity=np.array([len(set(a)&set(b))/15 for a,b in zip(tv['map_top15_reference_positions'],sv['map_top15_reference_positions'])]);loss=sv['recall'][:,:3]-tv['recall'][:,:3]
        distortion=np.zeros(len(selected));valid=np.zeros(len(selected),bool);vector_error=np.zeros(len(selected));eligible_mass=np.zeros(len(selected))
        target=order[np.searchsorted(ri[order],tv['truth_ids'])];assert np.array_equal(ri[target],tv['truth_ids'])
        for i in range(len(selected)):
            lo,hi=tv['truth_offsets'][i:i+2];ix=target[lo:hi];weights=tv['truth_weights'][lo:hi]*((ro[ix]==qo[i])&(ri[ix]!=tv['query_ids'][i]));eligible_mass[i]=weights.sum();tt,st=tm[ix].astype(np.float64),sm[ix].astype(np.float64)
            value,mask=distance_distortion(tq[i:i+1],sq[i:i+1],tt[None],st[None],tr[i:i+1],sr[i:i+1],weights[None]);distortion[i],valid[i]=value[0],mask[0]
            if eligible_mass[i]>0:vector_error[i]=np.sqrt(np.sum(weights*np.square((st-sq[i])-(tt-tq[i])).sum(1))/eligible_mass[i])
        total_weight=np.add.reduceat(tv['truth_weights'],tv['truth_offsets'][:-1]);np.testing.assert_allclose(total_weight,15.,rtol=0,atol=1e-12);np.testing.assert_allclose(eligible_mass/15.,tv['coverage'],rtol=0,atol=1e-12)
        positive=tr>0;ratio=np.zeros(len(tr));ratio[positive]=err[positive]/tr[positive];matrix=np.c_[mse,train[qo],mse-train[qo],fidelity,err,tr,sr,loss];names=['query_normalized_teacher_MSE','training_MSE_reweighted_to_query_window','query_minus_training_MSE','teacher_top15_retention','query_coordinate_error_native','teacher_map15_radius_native','student_map15_radius_native','B15_change','B250_change','B2000_change'];cohorts=dict(all=np.arange(len(selected)))
        for label,mask in [('error_under_one_radius',positive&(ratio<1)),('error_one_to_four_radii',positive&(ratio>=1)&(ratio<4)),('error_at_least_four_radii',positive&(ratio>=4))]:cohorts[label]=np.flatnonzero(mask)
        cohorts.update({f'owner_{i}':np.flatnonzero(qo==i) for i in range(16)});summaries={k:dict(queries=len(ix),statistics=profiles.mean_intervals(matrix[ix],families[ix])) for k,ix in cohorts.items() if len(ix)>=30};quantiles=[0,.1,.5,.9,.95,.99,1]
        arrays=out/f'd{dim}-diagnostic.npz';np.savez_compressed(arrays,query_ids=tv['query_ids'],families=families,owner=qo,features=matrix,coordinate_error_over_teacher_radius=ratio,positive_teacher_radius=positive,normalized_target_distance_distortion=distortion,valid_target_distance_distortion=valid,eligible_target_vector_error=vector_error,eligible_target_weight=eligible_mass)
        curve=[dict(update=v['update'],learning_rate=v['learning_rate'],balanced_owner_batch_MSE=float(np.mean(v['normalized_mse_per_owner']))) for v in fit['learning_curve']]
        rows.append(dict(dimension=dim,per_query=bind(arrays),feature_names=names,groups=summaries,training_rowweighted_MSE=float(np.average(train,weights=fit['training_rows_per_owner'])),training_equal_owner_MSE=float(train.mean()),training_MSE_per_owner=train.tolist(),curve=curve,coordinate_error_radii=dict(queries=int(positive.sum()),excluded_zero_teacher_radius=int((~positive).sum()),quantile_probabilities=quantiles,quantiles=np.quantile(ratio[positive],quantiles).tolist() if positive.any() else None,mean_interval=profiles.mean_intervals(ratio[positive,None],families[positive]) if positive.any() else None),relative_distance_distortion=dict(queries=int(valid.sum()),excluded_zero_radius_or_coverage=int((~valid).sum()),quantile_probabilities=quantiles,quantiles=np.quantile(distortion[valid],quantiles).tolist() if valid.any() else None,mean_interval=profiles.mean_intervals(distortion[valid,None],families[valid]) if valid.any() else None),identities=dict(query_roles_and_truth_exact=True,eligible_target_weight_over_k_equals_source_coverage=True),scope='Top15 retention uses stable-ID tie policy. Trainingloss reweightedtoqueryowners isfixedtraining statistic; querygap isnotfit/drawuncertainty. Radius-normalizeddistanceerror excludesinvalidrows explicitly andisinvarianttosimilaritytransforms. Descriptive errorbands areassociations, notcausalmechanism or modelselection.'))
    immutable(out/'diagnostic.json',dict(status='complete',registration=bind(REG),dataset=ds,dimensions=rows,question='Is substantialregressionerror already present ontraininginputs, andhowlargeis unseen errorrelative tolocalmapdetail?',validity='Fixed H21/H20 snapshots androles; independentmathematicalqualification, no newfit/projection/sourcegather.',mechanism='Separates training approximation, exposed-query gap, coordinate error atneighborhood scale, normalizedtargetdistance distortion andactualteacher-neighbor retention. Doesnotidentify capacityversusoptimizationcausally.',utility='Explains thetestedquality/costfailure andinformsone bounded changed-hypothesis followup, notpromotion.',uncertainty='Conditional2000family intervals on1024exposedfamilies/fixedfits; fixedbands, no simultaneous or fit/drawinference.',promotion='Not assessed',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def register():
    assert not REG.exists();pr=parent.registry();inputs={}
    for ds in ('openalex','monet'):
        out=parent.directory(ds);inputs[ds]=dict(projection=bind(out/'projection.json'),**{f'fit_d{d}':bind(out/f'fit-d{d}.json') for d in (2,3)},**{f'profile_d{d}':bind(out/f'd{d}-profile.json') for d in (2,3)})
    original=ROOT/'registrations/hierarchy-chart-projector-diagnostic-v1.json';assert read(original)['status']=='registered';failed=[ROOT/'jobs'/('55-chart-diagnostic-'+ds)/'receipt.json' for ds in inputs];assert all(read(p)['status']=='failed' for p in failed);assert all(not list((ROOT/'hierarchy'/ds/'chart-projector-diagnostic-v1').glob('*.npz')) for ds in inputs)
    paths=list(dict.fromkeys([str(__file__),str(Path(__file__).with_name('chart_projector_diagnostic.py')),*[b['path'] for b in pr['sources']]]));jobs=[dict(id='56-chart-diagnostic-v2-qualify',action='qualify',args=[],threads=2,memory=2,seconds=60,disk=.003,gpu=False,outputs=[QUAL])]+[dict(id='56-chart-diagnostic-v2-'+ds,action='run',args=[ds],threads=2,memory=8,seconds=300,disk=.004,gpu=False,outputs=[directory(ds)/'diagnostic.json']) for ds in inputs]
    with admission_lock(ROOT):
        f=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[read(checked(read(p)['spec'])) for p in (ROOT/'queue').glob('*.json') if not (ROOT/'jobs'/p.stem/'receipt.json').exists()];newdisk=sum(j['disk'] for j in jobs)+.005;peak=actual+sum(j['disk_gib'] for j in pending)+newdisk+.2;assert peak<6
        assert shutil.disk_usage('/data').free/GIB-(peak-actual)>=60 and shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        assert datetime.now(timezone.utc).timestamp()+sum(j['seconds']+20 for j in [*pending,*jobs])<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),parent=bind(parent.REG),original_diagnostic=bind(original),failed_attempts=[bind(p) for p in failed],execution_change='Original diagnostics stoppedbefore anyNPZ because source weights sumto15 whilecoverage isfraction. Only identity check changes to weight/k=coverage, with totalweight15 verified. WeightedRMSformulas alreadydividebyweightmass andremainunchanged. Addedweight-scalequalification; same data/readouts/bounds andnewexecutionidentity; failedcostsretained.',inputs=inputs,sources=[bind(p) for p in paths],trigger='AllH21quality-preservation guardsfailedbothspaces/dimensions; trainingnormalizedMSE remainsmaterialandqueryMSElarger. Servingcostimproves butcauseoflostdetail unresolved.',hypothesis='Globalnormalizedcoordinateerrorcanbe modest whilelargeagainstlocal15-neighbor radius; teacherneighborhood/targetreachabilitydistortion may explainlostdetail. Nonzero trainingerrorandquerygap can coexist; diagnostics do notseparatecapacityfromoptimization.',roles='Same1024exposeddensityfamilies,1Mreferences,existingH21/H20coordinate andprofile snapshots; trainingaggregateMSE/curves alreadyretained. No newfit/data/target/projection/confirmation/replication.',quantities='QuerynormalizedMSE, trainingowner-MSEreweightedtoqueryowners andgap; teacher15neighborretention; coordinateerror/teacher15radius; eligible-targetdistancenormalizedbyeachmap15radiusweightedRMSerror, similarityinvariant. Invalidzeroradius/zerocoverage rows countedandexplicitlymasked. Fixederrorbands<1,1to4,>=4 radii; associationsdescriptive.',qualification='Independenthand-computedweightederror, similaritytransforminvariance, excluded-targetzero massandzero-radius/coverage masks; realroles/targetmass identities.',gates='Descriptive diagnosis only; no new utility/promotion gate or model selection.',stopping='OneCPUattemptperstage,300s per dataset, no automaticretry or numericalsourceedits. An ambiguous capacity/work explanation remainsunresolved.',forecasts=dict(**f,actual_storage_gib=actual,new_retained_gib_bound=newdisk,prospective_storage_with_all_reservations_and_closeout_gib=peak),stages=[dict(j,outputs=list(map(str,j['outputs']))) for j in jobs]))
        for j in jobs:
            specval=spec(j['id'],MODULE+'.chart_projector_diagnostic_v2',[j['action'],*j['args']],threads=j['threads'],memory=j['memory'],seconds=j['seconds'],disk=j['disk'],outputs=j['outputs'],card='U8',experiment=EXPERIMENT,registration=REG,sources=paths,category='diagnostic');enqueue(specval,[dict(path=str(ENROLLED),status='complete')]+([] if j['action']=='qualify' else [dict(path=str(QUAL),status='passed')]))
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
