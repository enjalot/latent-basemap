"""Heldout fidelity and chart disagreement for the frozen learned insertion."""
from .common import *
from . import chart_projector as study,finer_atlas_evaluate as exact
from .window_population_evaluate import groups,add_metadata,pair,feature_names
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import truth
import numpy as np
import time


def metadata(ds):
    r=study.registry();out=study.directory(ds);inp=r['inputs'][ds];pre=read(checked(inp['support_prepare']));role=np.load(checked(pre['roles']));state=np.load(checked(pre['state']));root=np.load(checked(read(checked(inp['root_projection']))['arrays']));cohort=np.load(checked(read(checked(inp['cohort_projection']))['arrays']))
    return r,out,inp,pre,role,state,root,cohort


def score(ds,dim):
    start=time.monotonic();dim=int(dim);r,out,inp,pre,role,state,root,cohort=metadata(ds);pr=out/'projection.json'
    if not pr.exists() or dim not in read(pr)['available_dimensions']:
        immutable(out/f'd{dim}-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(study.REG),reason='No valid learned projection for this dimension',completed_utc=now()));return
    a=np.load(checked(read(pr)['arrays']));qm,rm=a[f'queries_d{dim}'],a[f'reference_d{dim}'];qi=np.asarray(role['query_ids'],np.int64);ri=np.asarray(role['reference_ids'][:study.REFERENCES],np.int64);qo,ro=root['query_owner'],root['reference_owner'][:study.REFERENCES];positions=role['selected_positions'];tp=checked(inp['truth']);tr=observed_training.load_truth(tp.parent)
    assert tr['query_ids_sha256']==truth.array_sha256(qi) and tr['reference_ids_sha256']==truth.array_sha256(ri);cal=np.arange(4096,5120);witness=np.array([cal[qo[cal]==i][0] for i in range(16)],np.int64);pilot=np.unique(np.r_[np.arange(4096,4352),witness]);tick=time.monotonic()
    vcal=exact.partitioned_score(qm[pilot],rm,qi[pilot],ri,canonical_subtruth(tr,pilot,qi[pilot]),qo[pilot],ro);elapsed=time.monotonic()-tick;ix=np.searchsorted(pilot,witness);oracle=exact.independent_oracle(qm[witness],rm,qi[witness],ri,canonical_subtruth(tr,witness,qi[witness]),qo[witness],ro,profiles.subset(vcal,ix));forecast=4*elapsed*len(positions)/len(pilot)+60;bound=600
    immutable(out/f'd{dim}-score-cost.json',dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',registration=bind(study.REG),pilot_rows=len(pilot),pilot_seconds=elapsed,calibration_oracle=oracle,forecast_remaining_seconds=forecast,bound_seconds=bound,formula='4*first256cal-plus-owner-witness-pilot*1024/pilotrows+60',created_utc=now()));assert forecast<bound-(time.monotonic()-start)
    use=canonical_subtruth(tr,positions,qi[positions]);tick=time.monotonic();v=exact.partitioned_score(qm[positions],rm,qi[positions],ri,use,qo[positions],ro);rank_s=time.monotonic()-tick;source=sources.Source(ds);reference=source.role('reference_clean',study.REFERENCES);assert np.array_equal(reference.ids,ri);q,pos,_=study.atlas.query_pack(ds,study.atlas.registry());qx=q['vectors'][pos[positions]]
    top=v['map_top15_reference_positions'];assert (top>=0).all();unique,inverse=np.unique(top,return_inverse=True);x=reference[unique];lookup=inverse.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(len(positions)):excess[i]=np.maximum(np.asarray(truth.source_distances(qx[i],x[lookup[i]],'cosine'),np.float64)-float(use['cutoff'][i]),0)
    v.update(top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(v));add_metadata(v,role,positions,cohort);baseline=read(checked(inp['baseline_profiles'][f'd{dim}']));oldv=dict(np.load(checked(baseline['per_query'])));pair(oldv,v);assert np.array_equal(v['eligible_reference_count'],oldv['eligible_reference_count']);density=[]
    for label in range(16):
        z=np.asarray(rm[ro==label],np.float64);_,counts=np.unique(z,axis=0,return_counts=True);density.append(dict(window=label,rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    path=out/f'd{dim}-profile.npz';np.savez_compressed(path,**{k:val for k,val in v.items() if isinstance(val,np.ndarray)})
    immutable(out/f'd{dim}-profile.json',dict(status='complete',registration=bind(study.REG),dataset=ds,dimension=dim,queries=len(positions),references=study.REFERENCES,projection=bind(pr),per_query=bind(path),truth_manifest=bind(tp),groups=groups(v),density=density,calibration_oracle=oracle,rank_seconds=rank_s,source_pca_verified_rows=source.verified_rows,
        validity='Fixed fulltruth/roles/16candidatewindows, inheritedcoverage andpayloadexact. QualifiedFP64ranks withfullreference16owner denseoracle; canonical inferencequalifications.',mechanism='Replace localteacher insertion function by fixed chart-head regression on extra reserved training inputs. Originaloverview androuting unchanged; no learnedscale sharing.',utility='Completequality/tail/coverage/density/movement and end-to-endcost; teachermimic error alone isnotmapquality.',promotion='Not assessed',uncertainty='Conditional fixedfits/1024exposedfamilies;2000bootstrap, no fit/draw or simultaneous inference.',elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()
    immutable(out/f'd{dim}-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(study.REG),profile=bind(out/f'd{dim}-profile.json'),completed_utc=now()))


def compare(ds):
    r=study.registry();out=study.directory(ds);data={};bindings={}
    for d in (2,3):
        for key,path in [(f'teacher_d{d}',checked(r['inputs'][ds]['baseline_profiles'][f'd{d}'])),(f'student_d{d}',out/f'd{d}-profile.json')]:
            if path.exists():v=read(path);data[key]=dict(np.load(checked(v['per_query'])));bindings[key]=bind(path)
    contrasts=[(f'amortization_d{d}',{f'teacher_d{d}':-1,f'student_d{d}':1}) for d in (2,3)]+[(f'dimension_{kind}',{f'{kind}_d2':-1,f'{kind}_d3':1}) for kind in ('teacher','student')]+[('dimension_amortization_interaction',dict(teacher_d2=1,teacher_d3=-1,student_d2=-1,student_d3=1))];comparisons=[];missing=[]
    for name,coefs in contrasts:
        absent=[m for m in coefs if m not in data]
        if absent:missing.append(dict(name=name,missing_models=absent));continue
        first=data[next(iter(coefs))]
        for m in coefs:pair(first,data[m])
        delta=sum(c*features(data[m]) for m,c in coefs.items());fam=first['query_families'];cohorts=dict(all=np.arange(len(fam)),original_source_boundary=np.flatnonzero(first['boundary']),original_source_interior=np.flatnonzero(~first['boundary']),overview_boundary=np.flatnonzero(first['overview_boundary']),overview_interior=np.flatnonzero(~first['overview_boundary']));cohorts.update({f'overview_window_{i}':np.flatnonzero(first['query_owner']==i) for i in range(16)});gs={k:profiles.mean_intervals(delta[ix],fam[ix]) for k,ix in cohorts.items() if len(ix)>=30};ci=np.asarray(gs['all']['ci95_percentile'])
        gate=None if 'interaction' in name else dict(B15_noninferiority=bool(ci[0,0]>=-.005),B250_noninferiority=bool(ci[1,0]>=-.005),B2000_noninferiority=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01)) if name.startswith('amortization') else dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))
        comparisons.append(dict(name=name,coefficients=coefs,inputs={m:bindings[m] for m in coefs},groups=gs,registered_utility=gate))
    immutable(out/'contrasts.json',dict(status='complete',registration=bind(study.REG),dataset=ds,comparisons=comparisons,unavailable=missing,feature_names=feature_names(next(iter(data.values()))),scientific_status='partial' if missing else 'complete',scope='Amortizationqualityguards differprospectivelyfrompositive dimensionmargin; fullservingcost also required. No equalityor full-systemindex-free claim, no promotion.',completed_utc=now()))


def movement(ds):
    r,out,inp,pre,role,state,root,cohort=metadata(ds);p=out/'projection.json'
    if not p.exists():immutable(out/'movement.json',dict(status='complete',scientific_status='unresolved',registration=bind(study.REG),reason='Missing projection',completed_utc=now()));return
    pr=read(p);a=np.load(checked(pr['arrays']));parent=state['root_training'][:study.ROOT_SUPPORT];rms=float(np.sqrt(np.square(parent.astype(np.float64)-parent.mean(0)).sum(1).mean()));selected=role['selected_positions'];values=[];names=[];records=[]
    for d in pr['available_dimensions']:
        teacherfit=np.load(checked(read(checked(inp[f'teacher_fit_d{d}']))['coordinates']));teacher=np.load(checked(read(checked(inp[f'teacher_projection_d{d}']))['arrays']));par=parent if d==2 else np.c_[parent,np.zeros(len(parent),np.float32)];_,trans=study.geometry.align_charts(teacherfit[:study.ROOT_SUPPORT],par,state['training_owner'][:study.ROOT_SUPPORT]);qo=root['query_owner'];z=study.base.apply_transform(a[f'queries_d{d}'],qo,trans);sib=study.base.apply_transform(a[f'queries_d{d}_sibling'],qo^1,trans);tz=study.base.apply_transform(teacher['queries_dense'],qo,trans);rootq=root['queries_global'];rootq=rootq if d==2 else np.c_[rootq,np.zeros(len(rootq),np.float32)]
        for label,val in [('root_child',np.linalg.norm(z-rootq,axis=1)),('sibling_disagreement',np.linalg.norm(z-sib,axis=1)),('teacher_coordinate_error',np.linalg.norm(z-tz,axis=1))]:names.append(f'd{d}_'+label);values.append(val[selected]/rms)
        norm=np.load(checked(read(out/f'fit-d{d}.json')['normalization']));normalized=np.square((a[f'queries_d{d}'][selected].astype(np.float64)-teacher['queries_dense'][selected])/norm['scale'][qo[selected]]).mean(1);names.append(f'd{d}_normalized_teacher_MSE');values.append(normalized);records.append(dict(dimension=d,teacher_fit=inp[f'teacher_fit_d{d}'],unchanged_teacher_frame_transforms={k:v.tolist() for k,v in trans.items()}))
    v=np.stack(values,axis=1);path=out/'movement.npz';np.savez_compressed(path,values=v,query_ids=role['query_ids'][selected],families=role['query_families'][selected]);immutable(out/'movement.json',dict(status='complete',scientific_status='complete' if len(pr['available_dimensions'])==2 else 'partial',registration=bind(study.REG),dataset=ds,metric_order=names,per_query=bind(path),root_rms=rms,mean_intervals=profiles.mean_intervals(v,role['query_families'][selected]),quantiles=np.quantile(v,[0,.1,.5,.9,.95,.99,1],axis=0).tolist(),transforms=records,scope='Teachertraining-only frames reused unchanged; no studentalignmentrefit. RMS movement and native normalizedMSE are distinct units. Sibling queries may beoutsideexperttrainingowner; no continuousseam guarantee. Fixedversionarrival invariance tested separately.',completed_utc=now()))
