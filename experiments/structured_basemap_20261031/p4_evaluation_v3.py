"""UNINSTALLED complete P4 profile primitives with prospectively frozen semantics.

No CLI, discovery, outcome selection or authority. A supervised producer binds
canonical roles/truth and freezes relation events/cohorts before projections.
All geometry/cohorts are descriptive; uncertainty is a separate paired stage.
"""
from __future__ import annotations
import copy
import math
import numpy as np
import torch
from experiments.benchmark_20261019.truth import array_sha256
from .architecture_truth_v1 import ordered_distances,canonical_block,complete_truth_identity
from .architecture_profiles_v1 import score_from_rank,point_window_rank
from .architecture_tail_profiles_v1 import source_excess
from .architecture_inverse_v1 import inverse_mass_thresholds
from .p4_components_v1 import radial_probability
from .p4_uncertainty_v2 import higher

TARGETS=np.asarray([.1,.25,.5,.75,.9],np.float64)
GEOMETRY_K=np.asarray([5,10,15,30,50],np.int64)


def exact_ids(ids,n):
    ids=np.asarray(ids)
    if ids.shape!=(n,) or ids.dtype!=np.int64 or len(np.unique(ids))!=n:raise ValueError('Exact ordered unique int64 IDs required')
    return ids


def coordinate_matrix(values,n):
    values=np.asarray(values)
    if values.shape!=(n,3) or values.dtype!=np.float32 or not np.isfinite(values).all():raise ValueError('Finite native FP32 3D coordinates required')
    return values


def quartiles(values,ids):
    values=np.asarray(values,np.float64);ids=exact_ids(ids,len(values))
    if values.shape!=ids.shape or np.isnan(values).any():raise ValueError('Complete defined cohort values required')
    order=np.lexsort((ids,values));result=np.empty(len(ids),np.int8)
    result[order]=(4*np.arange(len(ids),dtype=np.int64)//len(ids)).astype(np.int8)
    return result


def fit_regions(parent_coordinates,ids):
    """Training-only maxdepth4 longest-extent tree; stable IDs select median only."""
    ids=exact_ids(ids,len(parent_coordinates));values=coordinate_matrix(parent_coordinates,len(ids)).astype(np.float64)
    if not len(ids):raise ValueError('Nonempty calibration required')
    nodes={};leaves=[];root_extent=values.max(0)-values.min(0)
    def split(indices,path,depth):
        if not len(indices):
            nodes[path]=dict(leaf=True,region=int((path+'0'*(4-depth)) or '0',2),count=0,reason='empty_child');leaves.append(nodes[path]);return
        current=values[indices];extent=current.max(0)-current.min(0);axis=int(np.argmax(extent))
        if depth==4 or len(indices)<2 or extent[axis]==0:
            nodes[path]=dict(leaf=True,region=int((path+'0'*(4-depth)) or '0',2),count=len(indices),reason='depth_or_count_or_zero_extent');leaves.append(nodes[path]);return
        order=indices[np.lexsort((ids[indices],current[:,axis]))];middle=len(order)//2
        threshold=(float(values[order[middle-1],axis])+float(values[order[middle],axis]))/2
        left=indices[values[indices,axis]<=threshold];right=indices[values[indices,axis]>threshold]
        nodes[path]=dict(leaf=False,axis=axis,threshold=threshold,count=len(indices),left_count=len(left),right_count=len(right),
            median_expected_left=middle,tied_split_imbalance=len(left)-middle,extent=extent.tolist())
        split(left,path+'0',depth+1);split(right,path+'1',depth+1)
    split(np.arange(len(ids)), '',0)
    return dict(schema='p4-native-parent-regions-v1',nodes=nodes,root_extent=root_extent.tolist(),
        actual_leaf_count=len(leaves),empty_regions=[v['region'] for v in leaves if not v['count']],
        calibration_ids_sha256=array_sha256(ids),calibration_coordinates_sha256=array_sha256(parent_coordinates),
        policy='Coordinate-only routing; no ID tie-break at inference, no forced rebalance. Early leaves padded with left bits.')


def route_regions(tree,parent_coordinates):
    values=coordinate_matrix(parent_coordinates,len(parent_coordinates)).astype(np.float64)
    if tree['schema']!='p4-native-parent-regions-v1':raise ValueError('Frozen P4 tree required')
    regions=np.empty(len(values),np.int64);margins=np.full(len(values),np.inf,np.float64)
    for row,value in enumerate(values):
        path=''
        while not tree['nodes'][path]['leaf']:
            node=tree['nodes'][path];axis=node['axis'];cut=node['threshold'];extent=tree['root_extent'][axis]
            gap=abs(float(value[axis])-cut)
            normalized=gap/extent if extent>0 else (0. if gap==0 else np.inf)
            margins[row]=min(margins[row],normalized)
            path+='0' if value[axis]<=cut else '1'
        regions[row]=tree['nodes'][path]['region']
    return regions,margins


def make_cohorts(tree,parent_query,query_ids,query_source,calibration_source,truth):
    ids=exact_ids(query_ids,len(query_source));regions,boundary=route_regions(tree,parent_query)
    if truth.get('complete_truth_identity')!=complete_truth_identity(truth) or truth['query_ids_sha256']!=array_sha256(ids):
        raise ValueError('Cohorts require the exact complete tier/query source truth')
    if len(regions)!=len(ids) or len(calibration_source)<1:raise ValueError('Complete matched cohort source required')
    support=np.empty(len(ids),np.float64)
    calibration=canonical_block(calibration_source,np.arange(len(calibration_source)),query_source.shape[1])
    for start in range(0,len(ids),8):
        block=canonical_block(query_source,np.arange(start,min(start+8,len(ids))),query_source.shape[1])
        support[start:start+len(block)]=ordered_distances(block,calibration).min(1)
    return dict(region=regions,boundary_margin=boundary,boundary_quartile=quartiles(boundary,ids),
        support_distance_squared=support,support_quartile=quartiles(support,ids),
        source_radius_quartile=quartiles(truth['cutoff'],ids),source_boundary_multiple=np.asarray(truth['boundary_source_count'])>1,
        query_ids_sha256=array_sha256(ids),truth_identity=truth['complete_truth_identity'],tree=copy.deepcopy(tree),
        policy='Common training-parent/source cohorts; no candidate coordinate affects assignments.')


def freeze_relation_events(panels):
    """Panels in ascending reference size, query role order. No coordinates read."""
    counts=[len(p['reference_ids']) for p in panels]
    if counts!=sorted(counts) or len(set(counts))!=len(counts):raise ValueError('Distinct ascending reference tiers required')
    rng=np.random.Generator(np.random.PCG64(2026110141));result=[]
    for panel in panels:
        qi=exact_ids(panel['query_ids'],len(panel['query_ids']));ri=exact_ids(panel['reference_ids'],len(panel['reference_ids']))
        qf=np.asarray(panel['query_families']);rf=np.asarray(panel['reference_families']);truth=panel['truth']
        if qf.shape!=qi.shape or rf.shape!=ri.shape or qf.dtype!=np.int64 or rf.dtype!=np.int64:raise ValueError('Exact aligned family IDs required')
        if truth.get('complete_truth_identity')!=complete_truth_identity(truth):raise ValueError('Complete bound truth required')
        for key,values in [('query_ids_sha256',qi),('reference_ids_ordered_sha256',ri),('query_families_sha256',qf),('reference_families_sha256',rf)]:
            if truth[key]!=array_sha256(values):raise ValueError('Relation role/truth identities differ')
        order=np.argsort(ri,kind='stable');sorted_ids=ri[order];positive=[];weights=[];offsets=[0]
        negatives=np.full((len(qi),16),-1,np.int64);draw_counts=np.zeros((len(qi),16),np.int64);failure=None
        for row in range(len(qi)):
            lo,hi=truth['offsets'][row:row+2];tids=truth['ids'][lo:hi];sort=np.argsort(tids,kind='stable')
            ids=tids[sort];positions=np.searchsorted(sorted_ids,ids)
            if np.any(positions>=len(ri)) or not np.array_equal(sorted_ids[positions],ids):raise ValueError('Missing source-positive ID')
            pos=order[positions]
            if np.any(ri[pos]==qi[row]) or np.any(rf[pos]==qf[row]):raise ValueError('Forbidden relation positive')
            positive.extend(pos.tolist());weights.extend(truth['weights'][lo:hi][sort].tolist());offsets.append(len(positive))
            forbidden=set(int(v) for v in ids)
            for negative in range(16):
                accepted=False
                for attempt in range(100000):
                    position=int(order[int(rng.integers(0,len(ri),dtype=np.int64))]);draw_counts[row,negative]+=1
                    if ri[position]!=qi[row] and rf[position]!=qf[row] and int(ri[position]) not in forbidden:
                        negatives[row,negative]=position;accepted=True;break
                if not accepted:
                    failure=dict(query=row,negative=negative,reason='No accepted complement within fixed100000draw bound');break
            if failure is not None:break
        result.append(dict(status='unresolved' if failure is not None else 'complete',failure=failure,
            reference_count=len(ri),query_ids_sha256=array_sha256(qi),reference_ids_sha256=array_sha256(ri),
            query_families_sha256=array_sha256(qf),reference_families_sha256=array_sha256(rf),
            truth_identity=truth['complete_truth_identity'],positive_offsets=np.asarray(offsets,np.int64),
            positive_positions=np.asarray(positive,np.int64),positive_weights=np.asarray(weights,np.float64),
            negative_positions=negatives,accepted_negative_ids=np.where(negatives>=0,ri[np.maximum(negatives,0)],-1),
            draw_counts=draw_counts,generator_state=copy.deepcopy(rng.bit_generator.state),
            law='PCG64seed2026110141; scalar stable-ID reference draws, tier/query/negative order, whole-family/self/complete-positive exclusion; replacement allowed.'))
        # Each subsequent tier preserves the deterministic RNG position even if
        # one panel is unresolved. No replacement query or seed is introduced.
    return result


def relation_loss(query_coordinates,reference_coordinates,events,query_ids,reference_ids):
    qi=exact_ids(query_ids,len(query_coordinates));ri=exact_ids(reference_ids,len(reference_coordinates))
    q=coordinate_matrix(query_coordinates,len(qi));r=coordinate_matrix(reference_coordinates,len(ri))
    if events['query_ids_sha256']!=array_sha256(qi) or events['reference_ids_sha256']!=array_sha256(ri):raise ValueError('Frozen relation/projection identities differ')
    if events['status']!='complete':return np.full(len(qi),np.nan,np.float64)
    offsets=events['positive_offsets'];positions=events['positive_positions'];weights=events['positive_weights'];negatives=events['negative_positions']
    if len(offsets)!=len(qi)+1 or offsets[-1]!=len(positions) or len(positions)!=len(weights) or negatives.shape!=(len(qi),16):raise ValueError('Incomplete frozen relation events')
    result=np.empty(len(qi),np.float64)
    with torch.inference_mode():
        for row in range(len(qi)):
            lo,hi=offsets[row:row+2];pos=positions[lo:hi];negative=negatives[row]
            if np.any(pos<0) or np.any(pos>=len(ri)) or np.any(negative<0) or np.any(negative>=len(ri)):raise ValueError('Unresolved event index')
            def probability(selected):
                left=np.broadcast_to(q[row],(len(selected),3)).copy();right=np.ascontiguousarray(r[selected])
                return radial_probability(torch.from_numpy(left),torch.from_numpy(right),length=1.)[0].numpy().astype(np.float64)
            positive_q=probability(pos);negative_q=probability(negative)
            positive=math.fsum(float(w/15)*float(v) for w,v in zip(weights[lo:hi],-np.log(positive_q)))
            negative=math.fsum(float(v) for v in -np.log1p(-negative_q))/16
            result[row]=.1*positive+.9*negative
    return result


def distribution(values):
    values=np.asarray(values,np.float64).reshape(-1);defined=~np.isnan(values);selected=values[defined]
    def wire(v):return None if np.isnan(v) else ('positive_infinity' if v==np.inf else 'negative_infinity' if v==-np.inf else float(v))
    mean=None if not len(selected) else (float('inf') if np.isposinf(selected).any() else float('-inf') if np.isneginf(selected).any() else math.fsum(float(v) for v in selected)/len(selected))
    return dict(total=len(values),defined=int(defined.sum()),undefined=int((~defined).sum()),finite=int(np.isfinite(values).sum()),
        positive_infinity=int(np.isposinf(values).sum()),negative_infinity=int(np.isneginf(values).sum()),
        mean_among_defined=None if mean is None else wire(mean),
        quantiles_among_defined=None if not len(selected) else {str(p):wire(higher(selected,p)) for p in (0,.5,.95,.99,1.)},
        scope='Descriptive only; undefined rows stay in profile and make indispensable interval blocks unresolved.')


def summarize(profile,cohorts):
    n=len(profile['coverage']);masks={'all':np.ones(n,bool)}
    for name in ('boundary_quartile','support_quartile','source_radius_quartile'):
        for value in range(4):masks[name+'-'+str(value)]=cohorts[name]==value
    for value in (False,True):masks['source_boundary_multiple-'+str(value)]=cohorts['source_boundary_multiple']==value
    for region in range(16):masks['region-'+str(region)]=cohorts['region']==region
    result={}
    scalar=('coverage','excluded_mass','eligible_reference_count','source_excess','map_top15_source_mean_ratio','relation_loss','movement_norm')
    vectors=('recall','zero_recovery','conditional_recall','eligible_but_missed','inverse_budgets')
    for name,mask in masks.items():
        result[name]=dict(queries=int(mask.sum()),scalar={key:distribution(profile[key][mask]) for key in scalar},
            per_budget={key:[distribution(profile[key][mask,col]) for col in range(profile[key].shape[1])] for key in vectors})
    nonempty=[np.flatnonzero(cohorts['region']==region) for region in range(16) if np.any(cohorts['region']==region)]
    equal={}
    for key in scalar+vectors:
        values=np.asarray(profile[key],np.float64);values=values[:,None] if values.ndim==1 else values
        columns=[]
        for col in range(values.shape[1]):
            local=[]
            for indices in nonempty:
                part=values[indices,col]
                local.append(None if np.isnan(part).any() or (np.isposinf(part).any() and np.isneginf(part).any())
                    else float('inf') if np.isposinf(part).any() else float('-inf') if np.isneginf(part).any()
                    else math.fsum(float(v) for v in part)/len(part))
            value=(None if any(v is None for v in local) or (float('inf') in local and float('-inf') in local)
                else 'positive_infinity' if float('inf') in local else 'negative_infinity' if float('-inf') in local
                else math.fsum(local)/len(local))
            columns.append(dict(value=value,
                region_count=len(local),undefined_region_count=sum(v is None for v in local)))
        equal[key]=columns
    return dict(populations=result,equal_nonempty_region_means=equal,all_region_counts=[int(np.count_nonzero(cohorts['region']==i)) for i in range(16)],
        movement_rms=math.sqrt(math.fsum(float(v)*float(v) for v in profile['movement_norm'])/n),
        quantile_rule='Sorted higher index ceil(p*(N-1)); infinities retained, undefined count explicit.')


def complete_profile(query_source,reference_source,query_ids,reference_ids,query_families,reference_families,
                     truth,query_coordinates,reference_coordinates,parent_query,cohorts,events):
    qi=exact_ids(query_ids,len(query_source));ri=exact_ids(reference_ids,len(reference_source))
    q=coordinate_matrix(query_coordinates,len(qi));r=coordinate_matrix(reference_coordinates,len(ri));parent=coordinate_matrix(parent_query,len(qi))
    if truth.get('complete_truth_identity')!=complete_truth_identity(truth):raise ValueError('Complete bound source truth required')
    for key,values in [('query_ids_sha256',qi),('reference_ids_ordered_sha256',ri),('query_families_sha256',query_families),('reference_families_sha256',reference_families)]:
        if truth[key]!=array_sha256(np.asarray(values,np.int64)):raise ValueError('Complete source truth/profile role identities differ')
    if cohorts['query_ids_sha256']!=array_sha256(qi) or cohorts['truth_identity']!=truth['complete_truth_identity'] or events['truth_identity']!=truth['complete_truth_identity']:raise ValueError('Profile cohort/event provenance differs')
    for key,values in [('query_ids_sha256',qi),('reference_ids_sha256',ri),('query_families_sha256',query_families),('reference_families_sha256',reference_families)]:
        if events[key]!=array_sha256(np.asarray(values,np.int64)):raise ValueError('Frozen relation events/profile ordered identities differ')
    rank=point_window_rank(q,r,qi,ri,truth,query_families=query_families,reference_families=reference_families)
    profile=score_from_rank(qi,ri,truth,rank,query_families=query_families,reference_families=reference_families,budget_rounding_rule='ceil')
    excess=source_excess(query_source,reference_source,profile,truth)
    inverse=inverse_mass_thresholds(profile,15*TARGETS)
    delta=q.astype(np.float64)-parent.astype(np.float64);movement=np.zeros(len(q),np.float64)
    for column in range(3):movement+=delta[:,column]*delta[:,column]
    profile.update(**excess,**inverse,source_excess=excess['map_top15_source_excess'],
        relation_loss=relation_loss(q,r,events,qi,ri),zero_recovery=profile['recall']==0,
        movement_norm=np.sqrt(movement),movement_delta=delta)
    for key,value in cohorts.items():
        if isinstance(value,np.ndarray):profile['cohort_'+key]=value
    return profile,summarize(profile,cohorts),rank


def membership_and_excess(distance,ks):
    # Same expected-uniform tie semantics as the inherited multiscale panel;
    # copied as a side-effect-free primitive rather than importing its controller.
    d=np.asarray(distance,np.float64);order=np.argsort(d,kind='stable');sorted_d=d[order]
    starts=np.flatnonzero(np.r_[True,sorted_d[1:]!=sorted_d[:-1]]);ends=np.r_[starts[1:],len(d)];sizes=ends-starts
    low=np.empty(len(d));high=np.empty(len(d));low[order]=np.repeat(starts+1,sizes);high[order]=np.repeat(ends,sizes)
    size=high-low+1;members=[];excess=[]
    for k in ks:
        members.append(np.clip(k-low+1,0,size)/size)
        first=np.maximum(low,k+1);terms=np.maximum(high-first+1,0)
        excess.append(terms*(first+high-2*k)/(2*size))
    return np.asarray(members),np.asarray(excess)


def geometry_profile(source,coordinates,ids,families):
    ids=exact_ids(ids,len(source));families=np.asarray(families);coordinates=coordinate_matrix(coordinates,len(ids))
    if len(ids)!=256 or families.shape!=(256,) or families.dtype!=np.int64:raise ValueError('Exact fixed256 geometry panel required')
    x=canonical_block(source,np.arange(256),source.shape[1]);ds=ordered_distances(x,x);dm=ordered_distances(coordinates,coordinates)
    result=np.full((256,5,4),np.nan);counts=np.empty(256,np.int64)
    for row in range(256):
        legal=(ids!=ids[row])&(families!=families[row]);count=int(legal.sum());counts[row]=count
        if count<=2*int(GEOMETRY_K.max()):continue
        hs,es=membership_and_excess(ds[row,legal],GEOMETRY_K);hm,em=membership_and_excess(dm[row,legal],GEOMETRY_K)
        q=np.sum(hs*hm,axis=1)/GEOMETRY_K;r=(count*q-GEOMETRY_K)/(count-GEOMETRY_K)
        normal=2/(GEOMETRY_K*(2*(count+1)-3*GEOMETRY_K-1))
        result[row]=np.stack((q,r,1-normal*np.sum(hm*es,axis=1),1-normal*np.sum(hs*em,axis=1)),axis=1)
    return dict(per_query=result,ks=GEOMETRY_K.copy(),eligible_counts=counts,metric_order=['QNX','RNX','trustworthiness','continuity'],
        means=[[None if not np.isfinite(result[:,k,m]).all() else math.fsum(float(v) for v in result[:,k,m])/256 for m in range(4)] for k in range(5)],
        scope='Fixed256 unseen diagnostic against itself, self/whole-family exclusions; full ties averaged independently. Not full-reference topology.')
