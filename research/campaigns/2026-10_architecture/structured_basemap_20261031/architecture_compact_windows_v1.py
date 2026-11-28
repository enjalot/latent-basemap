"""Exact chart ranks using compact references, preserving full-population truth.

The private working set contains every chart member and every full-truth target.
Only chart members compete. Public identities and final profile validation use
original full arrays; no source target, reference member or tie is truncated.
"""
import numpy as np
from experiments.benchmark_20261019.truth import array_sha256
from .architecture_rank_v1 import exact_map_rank_tree,validate_architecture_truth,truth_identity
from .architecture_profiles_v1 import subset_truth,base_and_view_counts,point_window_rank as original


def point_window_rank(query_map,reference_map,query_ids,reference_ids,truth,*,query_families=None,reference_families=None,query_charts=None,reference_charts=None):
    if query_charts is None:
        return original(query_map,reference_map,query_ids,reference_ids,truth,query_families=query_families,reference_families=reference_families,query_charts=query_charts,reference_charts=reference_charts)
    if reference_charts is None:raise ValueError('Both chart arrays required')
    qi=np.asarray(query_ids,np.int64);ri=np.asarray(reference_ids,np.int64)
    qc=np.asarray(query_charts);rc=np.asarray(reference_charts)
    qm=np.asarray(query_map);rm=np.asarray(reference_map)
    validate_architecture_truth(truth,qi,ri,15)
    _,expected=base_and_view_counts(qi,ri,query_families,reference_families,qc,rc)
    if not np.isfinite(qm).all() or not np.isfinite(rm).all():raise ValueError('Full saved coordinates must be finite')
    n=len(qi);nt=len(truth['ids']);top_shape=(n,min(15,len(ri)))
    result=dict(rank_strictly_closer=np.full(nt,-1,np.int64),rank_tie_count=np.zeros(nt,np.int64),map_top15_reference_positions=np.full(top_shape,-1,np.int64),map_top15_distance_squared=np.full(top_shape,np.inf),eligible_reference_count=np.zeros(n,np.int64),query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)),reference_ids_ordered_sha256=array_sha256(ri),truth_identity=truth_identity(truth),query_families_sha256=array_sha256(np.asarray(query_families)) if query_families is not None else None,reference_families_aligned_sha256=array_sha256(np.asarray(reference_families)) if reference_families is not None else None,query_charts_sha256=array_sha256(qc),reference_charts_sha256=array_sha256(rc),backend='exact-compact-chart-working-set-v1',chart_dispatch={})
    order=np.argsort(ri,kind='stable');sorted_ids=ri[order]
    positions=np.searchsorted(sorted_ids,truth['ids'])
    if np.any(positions>=len(ri)) or np.any(sorted_ids[np.minimum(positions,len(ri)-1)]!=truth['ids']):raise ValueError('Full truth target absent')
    target_positions=order[positions]
    chart_order=np.argsort(rc,kind='stable');sorted_charts=rc[chart_order]
    for chart in np.unique(qc):
        selected=np.flatnonzero(qc==chart);sub,flat=subset_truth(truth,selected,qi[selected])
        lo,hi=np.searchsorted(sorted_charts,chart,side='left'),np.searchsorted(sorted_charts,chart,side='right')
        members=chart_order[lo:hi]
        work=np.union1d(members,target_positions[flat]);compact_ids=ri[work]
        # This is a private rank working-set identity, never a new truth result.
        sub['reference_ids_set_sha256']=array_sha256(np.sort(compact_ids))
        rank=exact_map_rank_tree(qm[selected],rm[work],qi[selected],compact_ids,sub,
            eligible_ref_mask=rc[work]==chart,
            query_families=np.asarray(query_families)[selected] if query_families is not None else None,
            reference_families=np.asarray(reference_families)[work] if reference_families is not None else None)
        for key in ('rank_strictly_closer','rank_tie_count'):result[key][flat]=rank[key]
        top=rank['map_top15_reference_positions'];mapped=np.where(top>=0,work[np.maximum(top,0)],-1)
        result['map_top15_reference_positions'][selected,:mapped.shape[1]]=mapped
        result['map_top15_distance_squared'][selected,:mapped.shape[1]]=rank['map_top15_distance_squared']
        result['eligible_reference_count'][selected]=rank['eligible_reference_count']
        result['chart_dispatch'][str(int(chart))]=dict(**rank['dispatch'],working_reference_count=len(work),full_reference_count=len(ri),chart_reference_count=len(members))
    if not np.array_equal(expected,result['eligible_reference_count']):raise ValueError('Full independent chart eligibility mismatch')
    return result


def qualify():
    from .architecture_truth_v1 import build_truth
    from .architecture_profiles_v1 import score_from_rank
    rng=np.random.Generator(np.random.PCG64(71));n=257;q=19
    ri=np.arange(n,dtype=np.int64);qi=np.r_[np.arange(4),np.arange(1000,1000+q-4)].astype(np.int64)
    rf=np.arange(n,dtype=np.int64)//2;qf=np.r_[rf[:4],np.arange(2000,2000+q-4)].astype(np.int64)
    sr=rng.integers(-3,4,(n,4)).astype(np.float32);sq=np.r_[sr[:4],rng.integers(-3,4,(q-4,4))].astype(np.float32)
    truth=build_truth(sq,sr,qi,ri,qf,rf,provenance={'fixture':'compact rank full targets'},query_batch_rows=q,reference_chunk_rows=n,maximum_tied_entries=5000)
    rc=np.arange(n,dtype=np.int64)%17;qc=np.r_[rc[:4],np.arange(q-4)%18].astype(np.int64)
    cases=[]
    for dims in (2,3):
        rm=rng.integers(-2,3,(n,dims)).astype(np.float32);qm=rng.integers(-2,3,(q,dims)).astype(np.float32);qm[:4]=rm[:4]
        args=dict(query_families=qf,reference_families=rf,query_charts=qc,reference_charts=rc)
        a=original(qm,rm,qi,ri,truth,**args);b=point_window_rank(qm,rm,qi,ri,truth,**args)
        keys=('rank_strictly_closer','rank_tie_count','map_top15_reference_positions','map_top15_distance_squared','eligible_reference_count')
        for key in keys:
            if not np.array_equal(a[key],b[key]):raise AssertionError('Compact rank differs: '+key)
        pa=score_from_rank(qi,ri,truth,a,**args,budget_rounding_rule='ceil');pb=score_from_rank(qi,ri,truth,b,**args,budget_rounding_rule='ceil')
        for key,value in pa.items():
            if isinstance(value,np.ndarray) and not np.array_equal(value,pb[key],equal_nan=value.dtype.kind=='f'):raise AssertionError('Full profile differs: '+key)
        cases.append(dict(dimensions=dims,queries=q,references=n,empty_chart=True,family_exclusions=True,source_map_ties=True,full_profile_exact=True))
    return dict(passed=True,cases=cases)
