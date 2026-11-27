"""H24 draft: support/partition interaction, fixed-target density and seams."""
from .common import *
from . import finer_support as study,finer_atlas_evaluate as exact
from .window_population_evaluate import groups,add_metadata,pair,feature_names
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import truth
import numpy as np
import sys,time


def metadata(ds):
    r=study.registry();out=study.directory(ds);pre=read(out/'prepare.json');role=np.load(checked(pre['roles']));state=np.load(checked(pre['state']))
    root=np.load(checked(read(checked(r['inputs'][ds]['root_projection']))['arrays']));cohort=np.load(checked(read(checked(r['inputs'][ds]['cohort_projection']))['arrays']))
    return r,out,pre,role,state,root,cohort


def score(ds,pop,variant):
    start=time.monotonic();assert pop in study.POPULATIONS and variant in study.VARIANTS;r,out,pre,role,state,root,cohort=metadata(ds);tag=pop+'-'+variant
    projection=bind(out/'projection.json');a=np.load(checked(read(checked(projection))['arrays']));n=1000000 if pop=='1000000' else 4000000
    qm,rm=a['queries_'+variant],a['reference_'+variant][:n];qi=np.asarray(role['query_ids'],np.int64);ri=np.asarray(role['reference_ids'][:n],np.int64);qo,ro=state['query_owner'],state['reference_owner'][:n];selected=role['selected_positions']
    tk='small_truth' if pop=='1000000' else 'fixed_truth' if pop.endswith('fixed1000000') else 'current_truth';tp=checked(r['inputs'][ds][tk]);tr=observed_training.load_truth(tp.parent)
    assert tr['query_ids_sha256']==truth.array_sha256(qi) and tr['reference_ids_sha256']==truth.array_sha256(ri)
    pilot,witness=state['calibration_pilot'],state['calibration_witness'];assert len(witness)==64;tick=time.monotonic()
    vcal=exact.partitioned_score(qm[pilot],rm,qi[pilot],ri,canonical_subtruth(tr,pilot,qi[pilot]),qo[pilot],ro);elapsed=time.monotonic()-tick;ix=np.searchsorted(pilot,witness);assert np.array_equal(pilot[ix],witness)
    oracle=exact.independent_oracle(qm[witness],rm,qi[witness],ri,canonical_subtruth(tr,witness,qi[witness]),qo[witness],ro,profiles.subset(vcal,ix));forecast=4*elapsed*len(selected)/len(pilot)+60;bound=600 if n==1000000 else 1800;remaining=bound-(time.monotonic()-start)
    immutable(out/(tag+'-cost.json'),dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(study.REG),pilot_rows=len(pilot),pilot_seconds=elapsed,full_reference_all64_owner_oracle=oracle,forecast_remaining_seconds=forecast,available_seconds=remaining,formula='4*first256cal-plus-each64owner pilot*1024/pilotrows+60',created_utc=now()));assert forecast<remaining
    use=canonical_subtruth(tr,selected,qi[selected]);tick=time.monotonic();v=exact.partitioned_score(qm[selected],rm,qi[selected],ri,use,qo[selected],ro);rank_s=time.monotonic()-tick
    source=sources.Source(ds);ref=source.role('reference_clean',n);assert np.array_equal(ref.ids,ri);q,pos,_=study.atlas.query_pack(ds,study.atlas.registry());qx=q['vectors'][pos[selected]]
    top=v['map_top15_reference_positions'];assert (top>=0).all();unique,inverse=np.unique(top,return_inverse=True);x=ref[unique];lookup=inverse.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(len(selected)):excess[i]=np.maximum(np.asarray(truth.source_distances(qx[i],x[lookup[i]],'cosine'),np.float64)-float(use['cutoff'][i]),0)
    v.update(top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(v));add_metadata(v,role,selected,cohort);assert np.array_equal(v['query_owner'],qo[selected]//4);v['fine_owner']=qo[selected]
    old=read(checked(r['inputs'][ds]['baseline_profiles'][pop]['small64']));oldv=dict(np.load(checked(old['per_query'])));pair(oldv,v)
    assert np.array_equal(v['fine_owner'],oldv['fine_owner']) and np.array_equal(v['eligible_reference_count'],oldv['eligible_reference_count'])
    density=[]
    for owner in range(64):
        z=np.asarray(rm[ro==owner],np.float64);_,counts=np.unique(z,axis=0,return_counts=True)
        density.append(dict(window=owner,parent=owner//4,rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    path=out/(tag+'.npz');np.savez_compressed(path,**{k:x for k,x in v.items() if isinstance(x,np.ndarray)})
    fine=[dict(owner=int(i),queries=int(np.sum(v['fine_owner']==i)),recall_mean=v['recall'][v['fine_owner']==i].mean(0).tolist(),coverage_mean=float(v['coverage'][v['fine_owner']==i].mean())) for i in np.unique(v['fine_owner'])]
    immutable(out/(tag+'.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=pop,variant=variant,dimension=3,queries=len(selected),references=n,projection=projection,per_query=bind(path),truth_manifest=bind(tp),groups=groups(v),density=density,fine_owner_descriptive_only=fine,calibration_oracle=oracle,rank_seconds=rank_s,
        validity='Same H18 fine owners, full-source targets and denominator; coverage/payload exact. Qualified FP64 map ranks and every64-owner full-reference calibration oracle.',mechanism='New262k geometry with old65k or dense262k anchors; original64-window overview partition fixed. Support is not a pure capacity/equal-compute intervention.',utility='Full six-budget/tail/coverage/inverse/source-excess/density/cohort profile.',uncertainty='Conditional2000family bootstrap on1024exposed families and fixed fits; no fit/draw or simultaneous inference.',promotion='Not assessed',source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def attempt(ds,pop,variant):
    study.registry();out=study.directory(ds)
    if (out/'projection.json').exists():score(ds,pop,variant);result=dict(scientific_status='complete',profile=bind(out/(pop+'-'+variant+'.json')))
    else:result=dict(scientific_status='unresolved',reason='No valid projection after bounded fit/projection attempts')
    immutable(out/(pop+'-'+variant+'-attempt.json'),dict(status='complete',registration=bind(study.REG),**result,completed_utc=now()))


def load_cells(ds,pop):
    r=study.registry();out=study.directory(ds);paths={k:checked(b) for k,b in r['inputs'][ds]['baseline_profiles'][pop].items()}
    paths.update({f'large64_{v}':out/(pop+'-'+v+'.json') for v in study.VARIANTS});data={};bindings={}
    for key,p in paths.items():
        if p.exists():data[key]=dict(np.load(checked(read(p)['per_query'])));bindings[key]=bind(p)
    return data,bindings


def compare(ds,pop):
    r=study.registry();out=study.directory(ds);data,bindings=load_cells(ds,pop)
    contrasts=[('support_in_16',dict(small16=-1,large16_dense=1)),('support_in_64',dict(small64=-1,large64_dense=1)),
        ('partition_at_65k',dict(small16=-1,small64=1)),('partition_at_262k',dict(large16_dense=-1,large64_dense=1)),
        ('support_partition_interaction',dict(small16=1,small64=-1,large16_dense=-1,large64_dense=1)),
        ('fine_geometry_at_old_anchors',dict(small64=-1,large64_fixed=1)),('fine_anchor_density',dict(large64_fixed=-1,large64_dense=1)),
        ('partition_new_geometry_old_anchors',dict(large16_fixed=-1,large64_fixed=1)),
        ('anchor_density_partition_interaction',dict(large16_fixed=1,large16_dense=-1,large64_fixed=-1,large64_dense=1))]
    result=[];missing=[]
    for name,coefs in contrasts:
        absent=[k for k in coefs if k not in data]
        if absent:missing.append(dict(name=name,missing_models=absent));continue
        first=data[next(iter(coefs))];partitions={64 if '64' in k else 16 for k in coefs}
        for k in coefs:
            pair(first,data[k],same_coverage=len(partitions)==1)
            if len(partitions)==1:assert np.array_equal(first['eligible_reference_count'],data[k]['eligible_reference_count'])
        delta=sum(c*features(data[k]) for k,c in coefs.items());families=first['query_families'];cohorts=dict(all=np.arange(len(families)),original_source_boundary=np.flatnonzero(first['boundary']),original_source_interior=np.flatnonzero(~first['boundary']),overview_boundary=np.flatnonzero(first['overview_boundary']),overview_interior=np.flatnonzero(~first['overview_boundary']))
        cohorts.update({f'original_overview_window_{i}':np.flatnonzero(first['query_owner']==i) for i in range(16)});gs={k:profiles.mean_intervals(delta[ix],families[ix]) for k,ix in cohorts.items() if len(ix)>=30};ci=np.asarray(gs['all']['ci95_percentile'])
        gate=None if 'interaction' in name else dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))
        result.append(dict(name=name,coefficients=coefs,inputs={k:bindings[k] for k in coefs},groups=gs,registered_utility=gate))
    immutable(out/(pop+'-contrasts.json'),dict(status='complete',scientific_status='partial' if missing else 'complete',registration=bind(study.REG),dataset=ds,population=pop,comparisons=result,unavailable=missing,feature_names=feature_names(next(iter(data.values()))),scope='Native3D only. Two-by-two support/partition endpoints; support includes fitted geometry and anchor density. Additional old-anchor controls give a sequential decomposition, not every fit/index combination. Cross-partition coverage may differ; all denominators remain full source truth. Conditional fixed-fit inference, no promotion.',completed_utc=now()))


def density(ds):
    study.registry();out=study.directory(ds);cells=[load_cells(ds,p) for p in study.POPULATIONS];result=[];missing=[]
    for variant in study.VARIANTS:
        key='large64_'+variant
        if any(key not in data for data,_ in cells):missing.append(variant);continue
        small,current,fixed=[data[key] for data,_ in cells];paths=[b[key] for _,b in cells];pair(small,fixed,same_budgets=False)
        assert np.all(fixed['rank_strictly_closer']>=small['rank_strictly_closer']) and np.all(fixed['rank_tie_count']>=small['rank_tie_count']) and np.all(fixed['recall'][:,:3]<=small['recall'][:,:3]+1e-12)
        pair(fixed,current,same_truth=False,same_coverage=False)
        for a,b,name,pa,pb in ((small,fixed,'fixed1m_target_competition',paths[0],paths[2]),(fixed,current,'changed_source_targets',paths[2],paths[1]),(small,current,'total_population_change',paths[0],paths[1])):
            result.append(dict(variant=variant,name=name,before=pa,after=pb,paired=profiles.mean_intervals(features(b)-features(a),b['query_families'])))
    immutable(out/'density-contrasts.json',dict(status='complete',scientific_status='partial' if missing else 'complete',registration=bind(study.REG),dataset=ds,comparisons=result,unavailable=missing,scope='Same fixed64-window maps; competition against fixed1M targets separated from replacement of source neighborhoods.',completed_utc=now()))


def movement(ds):
    r,out,pre,role,state,root,cohort=metadata(ds);p=out/'projection.json'
    if not p.exists():immutable(out/'movement.json',dict(status='complete',scientific_status='unresolved',registration=bind(study.REG),reason='No valid projection',completed_utc=now()));return
    a=np.load(checked(read(p)['arrays']));old=np.load(checked(r['inputs'][ds]['small64_retained_arrays']));parent=state['root_training'][:study.SMALL];rms=float(np.sqrt(np.square(parent.astype(np.float64)-parent.mean(0)).sum(1).mean()));rootq=np.c_[root['queries_global'],np.zeros(len(root['queries_global']),np.float32)];selected=role['selected_positions'];values=[];names=[]
    oldz,oldsib=old['queries_attraction_aligned'],old['queries_attraction_sibling_aligned']
    oldroot=np.linalg.norm(oldz-rootq,axis=1);oldgap=np.linalg.norm(oldz-oldsib,axis=1)
    for variant in study.VARIANTS:
        z,sib=a['queries_'+variant+'_aligned'],a['queries_'+variant+'_sibling_aligned']
        for label,value in [('root_child',np.linalg.norm(z-rootq,axis=1)),('sibling_disagreement',np.linalg.norm(z-sib,axis=1)),('version_movement',np.linalg.norm(z-oldz,axis=1)),('root_child_change',np.linalg.norm(z-rootq,axis=1)-oldroot),('sibling_disagreement_change',np.linalg.norm(z-sib,axis=1)-oldgap)]:names.append(variant+'_'+label);values.append(value[selected]/rms)
    names.append('anchor_density_movement');values.append(np.linalg.norm(a['queries_dense_aligned']-a['queries_fixed_aligned'],axis=1)[selected]/rms)
    v=np.stack(values,axis=1);path=out/'movement.npz';np.savez_compressed(path,values=v,query_ids=role['query_ids'][selected],families=role['query_families'][selected])
    immutable(out/'movement.json',dict(status='complete',scientific_status='complete',registration=bind(study.REG),dataset=ds,metric_order=names,per_query=bind(path),root_rms=rms,mean_intervals=profiles.mean_intervals(v,role['query_families'][selected]),quantiles=np.quantile(v,[0,.1,.5,.9,.95,.99,1],axis=0).tolist(),old_snapshot=r['inputs'][ds]['small64_retained_arrays'],scope='Same64 chart identities/sibling pairs. Old/new frames both aligned on common original65k training only. Rootz0 gauge; sampled displacements are not continuous seams. Version change differs from arrival drift.',completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
