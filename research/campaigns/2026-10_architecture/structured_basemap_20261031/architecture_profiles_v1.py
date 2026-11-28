"""UNADMITTED exact profile assembly for fixed point-selected windows.

Source truth remains full-population. Whole-family source exclusions are base
population exclusions, while chart membership changes only map eligibility.
All dimensions/family/tie paths require separate numerical qualification.
"""
from __future__ import annotations

import numpy as np
import math
import json

from experiments.benchmark_20261019.metrics import _half_up
from experiments.benchmark_20261019.truth import array_sha256
from .architecture_rank_v1 import exact_map_rank_tree, truth_identity, validate_architecture_truth


def subset_truth(truth,positions,query_ids):
    positions=np.asarray(positions,np.int64)
    chunks=[np.arange(truth['offsets'][q],truth['offsets'][q+1]) for q in positions]
    selected=np.concatenate(chunks) if chunks else np.empty(0,np.int64)
    result=dict(truth)
    result.update(offsets=np.r_[0,np.cumsum([len(v) for v in chunks])].astype(np.int64),
                  ids=truth['ids'][selected],weights=truth['weights'][selected],
                  query_ids_sha256=array_sha256(np.asarray(query_ids,np.int64)))
    for key in ('cutoff','eligible_counts'):
        if key in truth:result[key]=truth[key][positions]
    return result,selected


def point_window_rank(query_map,reference_map,query_ids,reference_ids,truth,
                      *,query_families=None,reference_families=None,
                      query_charts=None,reference_charts=None):
    """One tree per requested chart; no query-by-reference ID expansion."""
    if (query_charts is None)!=(reference_charts is None):raise ValueError('Both hard membership arrays required')
    if query_charts is None:
        return exact_map_rank_tree(query_map,reference_map,query_ids,reference_ids,truth,
            query_families=query_families,reference_families=reference_families)
    qc=np.asarray(query_charts);rc=np.asarray(reference_charts)
    if qc.shape!=(len(query_ids),) or rc.shape!=(len(reference_ids),) or qc.dtype.kind not in 'iu' or rc.dtype.kind not in 'iu':
        raise ValueError('One registered integer chart per source row')
    # Validate the complete original identity before any population subset.
    validate_architecture_truth(truth,np.asarray(query_ids,np.int64),np.asarray(reference_ids,np.int64),15)
    _,expected_view=base_and_view_counts(query_ids,reference_ids,query_families,reference_families,qc,rc)
    n=len(query_ids);nt=len(truth['ids']);top_shape=(n,min(15,len(reference_ids)))
    result=dict(rank_strictly_closer=np.full(nt,-1,np.int64),rank_tie_count=np.zeros(nt,np.int64),
        map_top15_reference_positions=np.full(top_shape,-1,np.int64),map_top15_distance_squared=np.full(top_shape,np.inf),
        eligible_reference_count=np.zeros(n,np.int64),query_ids_sha256=array_sha256(np.asarray(query_ids,np.int64)),
        reference_ids_set_sha256=array_sha256(np.sort(np.asarray(reference_ids,np.int64))),
        reference_ids_ordered_sha256=array_sha256(np.asarray(reference_ids,np.int64)),
        truth_identity=truth_identity(truth),
        query_families_sha256=array_sha256(np.asarray(query_families)) if query_families is not None else None,
        reference_families_aligned_sha256=array_sha256(np.asarray(reference_families)) if reference_families is not None else None,
        query_charts_sha256=array_sha256(qc),reference_charts_sha256=array_sha256(rc),
        backend='architecture-exact-point-window-family-rank-v1',chart_dispatch={})
    for chart in np.unique(qc):
        selected=np.flatnonzero(qc==chart);sub,flat=subset_truth(truth,selected,np.asarray(query_ids)[selected])
        rank=exact_map_rank_tree(np.asarray(query_map)[selected],reference_map,np.asarray(query_ids)[selected],reference_ids,sub,
            eligible_ref_mask=rc==chart,query_families=np.asarray(query_families)[selected] if query_families is not None else None,
            reference_families=reference_families)
        for key in ('rank_strictly_closer','rank_tie_count'):result[key][flat]=rank[key]
        for key in ('map_top15_reference_positions','map_top15_distance_squared','eligible_reference_count'):
            result[key][selected]=rank[key]
        result['chart_dispatch'][str(int(chart))]=rank['dispatch']
    if not np.array_equal(expected_view,result['eligible_reference_count']):
        raise ValueError('Independent point-window eligibility mismatch')
    return result


def base_and_view_counts(query_ids,reference_ids,query_families,reference_families,query_charts,reference_charts):
    qi=np.asarray(query_ids,np.int64);ri=np.asarray(reference_ids,np.int64)
    if len(ri)==0 or len(np.unique(ri))!=len(ri):raise ValueError('Nonempty unique reference IDs required')
    if (query_families is None)!=(reference_families is None):raise ValueError('Both family identities required')
    if (query_charts is None)!=(reference_charts is None):raise ValueError('Both routing identities required')
    qf=np.asarray(query_families) if query_families is not None else None
    rf=np.asarray(reference_families) if reference_families is not None else None
    qc=np.asarray(query_charts) if query_charts is not None else None
    rc=np.asarray(reference_charts) if reference_charts is not None else None
    for q,r in ((qf,rf),(qc,rc)):
        if q is not None and (q.shape!=qi.shape or r.shape!=ri.shape or q.dtype.kind not in 'iu' or r.dtype.kind not in 'iu'):
            raise ValueError('Family/chart identity must align with all source rows')
    order=np.argsort(ri,kind='stable');sorted_ids=ri[order];self_positions=np.searchsorted(sorted_ids,qi)
    has_self=self_positions<len(ri)
    has_self &= sorted_ids[np.minimum(self_positions,len(ri)-1)]==qi
    self_reference=order[np.minimum(self_positions,len(ri)-1)]
    if qf is not None:
        if np.any(rf[self_reference[has_self]]!=qf[has_self]):raise ValueError('Stable-ID family conflict')
        families,counts=np.unique(rf,return_counts=True);positions=np.searchsorted(families,qf)
        present=positions<len(families);present &= families[np.minimum(positions,len(families)-1)]==qf
        same=np.where(present,counts[np.minimum(positions,len(families)-1)],0)
        full=len(ri)-same
    else:full=len(ri)-has_self.astype(np.int64)
    if qc is None:return full.astype(np.int64),full.astype(np.int64)
    if np.any(rc[self_reference[has_self]]!=qc[has_self]):raise ValueError('Stable-ID hard chart conflict')
    view=np.empty(len(qi),np.int64)
    for chart in np.unique(qc):
        rows=np.flatnonzero(qc==chart);members=rc==chart;count=int(members.sum())
        if rf is None:view[rows]=count-(has_self[rows]&members[self_reference[rows]])
        elif count:
            fam,counts=np.unique(rf[members],return_counts=True);positions=np.searchsorted(fam,qf[rows])
            present=positions<len(fam);present &= fam[np.minimum(positions,len(fam)-1)]==qf[rows]
            view[rows]=count-np.where(present,counts[np.minimum(positions,len(fam)-1)],0)
        else:view[rows]=0
    return full.astype(np.int64),view


def score_from_rank(query_ids,reference_ids,truth,rank,*,query_families=None,reference_families=None,
                    query_charts=None,reference_charts=None,truth_scope='current_reference',budget_rounding_rule):
    """Complete six-budget profile from exact, population-bound rank intervals.

    The fixed-original-truth density diagnostic is explicitly labelled and
    requires its producer's preserved-original identity and current reference
    identity. It never masquerades as current4M nearest-neighbor quality.
    """
    qi=np.asarray(query_ids,np.int64);ri=np.asarray(reference_ids,np.int64)
    if len(ri)==0 or len(np.unique(ri))!=len(ri):raise ValueError('Nonempty unique reference IDs required')
    offsets,tids,weights=validate_architecture_truth(truth,qi,ri,15)
    if rank['query_ids_sha256']!=array_sha256(qi) or rank['reference_ids_set_sha256']!=array_sha256(np.sort(ri)):
        raise ValueError('Map rank/truth population mismatch')
    if rank['reference_ids_ordered_sha256']!=array_sha256(ri) or rank['truth_identity']!=truth_identity(truth):
        raise ValueError('Map rank ordered-reference or exact truth identity mismatch')
    if budget_rounding_rule not in ('half_up','ceil'):raise ValueError('Prospectively registered budget rounding required')
    rounding=_half_up if budget_rounding_rule=='half_up' else math.ceil
    for key,value in [('query_families_sha256',query_families),('reference_families_aligned_sha256',reference_families)]:
        if rank.get(key)!=(array_sha256(np.asarray(value)) if value is not None else None):raise ValueError('Rank family binding mismatch')
    for key,value in [('query_charts_sha256',query_charts),('reference_charts_sha256',reference_charts)]:
        if value is not None and rank.get(key)!=array_sha256(np.asarray(value)):raise ValueError('Rank hard membership binding mismatch')
    full,view=base_and_view_counts(qi,ri,query_families,reference_families,query_charts,reference_charts)
    if not np.array_equal(view,rank['eligible_reference_count']):raise ValueError('Independent eligible-count check failed')
    if truth_scope=='current_reference':
        if not np.array_equal(np.asarray(truth['eligible_counts']),full):raise ValueError('Full source-truth base exclusions differ')
    elif truth_scope=='fixed_original_truth_competition':
        if truth.get('scope')!=truth_scope or not truth.get('original_truth_binding') or not truth.get('registered_density_pair'):
            raise ValueError('Fixed-target diagnostic needs preserved original truth and registered pair identities')
    else:raise ValueError('Unknown source-truth estimand')
    strict=np.asarray(rank['rank_strictly_closer'],np.int64);ties=np.asarray(rank['rank_tie_count'],np.int64)
    if strict.shape!=tids.shape or ties.shape!=tids.shape or np.any((strict<0)!=(ties==0)) or np.any(ties<0):
        raise ValueError('Invalid exact rank intervals')
    order=np.argsort(ri,kind='stable');position=np.searchsorted(ri[order],tids)
    if np.any(position>=len(ri)) or np.any(ri[order[np.minimum(position,len(ri)-1)]]!=tids):raise ValueError('Missing full-truth reference')
    position=order[position];qfamily=np.asarray(query_families) if query_families is not None else None
    rfamily=np.asarray(reference_families) if reference_families is not None else None
    qchart=np.asarray(query_charts) if query_charts is not None else None
    rchart=np.asarray(reference_charts) if reference_charts is not None else None
    # Fractions use the full declared population N, before either base
    # family/self exclusions or view filtering. Actual budgets clip to legal
    # eligible counts. DENSITY-PAIR requires ceil; other card rosters must name
    # their rule explicitly before outcomes. No inherited default overrides it.
    nominal=[15,250,2000,*[rounding(len(ri)*f) for f in (.0001,.001,.01)]]
    requested=np.broadcast_to(np.asarray(nominal,np.int64),(len(qi),6)).copy()
    actual=np.minimum(requested,view[:,None]);coverage=np.zeros(len(qi));recall=np.zeros(actual.shape,np.float64)
    conditional=np.full(actual.shape,np.nan);top=np.asarray(rank['map_top15_reference_positions'],np.int64)
    top_dist=np.asarray(rank['map_top15_distance_squared'],np.float64)
    if top.shape!=(len(qi),min(15,len(ri))) or top_dist.shape!=top.shape or np.any(top<-1) or np.any(top>=len(ri)):
        raise ValueError('Invalid returned map candidate panel')
    for q in range(len(qi)):
        lo,hi=offsets[q:q+2];pos=position[lo:hi];eligible=ri[pos]!=qi[q]
        if qfamily is not None:
            if np.any(rfamily[pos]==qfamily[q]):raise ValueError('Source truth contains excluded query family')
            eligible &= rfamily[pos]!=qfamily[q]
        if qchart is not None:eligible &= rchart[pos]==qchart[q]
        if not np.array_equal(strict[lo:hi]>=0,eligible):raise ValueError('Rank eligibility differs from registered view')
        if np.any(strict[lo:hi][eligible]+ties[lo:hi][eligible]>view[q]):raise ValueError('Rank interval exceeds eligible view')
        coverage[q]=weights[lo:hi][eligible].sum()/15
        if eligible.any():
            credit=np.clip((actual[q,:,None]-strict[lo:hi][eligible])/ties[lo:hi][eligible],0,1)
            recall[q]=(credit*weights[lo:hi][eligible]).sum(1)/15
        if coverage[q]>0:conditional[q]=recall[q]/coverage[q]
        selected=top[q][top[q]>=0]
        if len(selected)!=min(15,view[q]) or len(np.unique(selected))!=len(selected):raise ValueError('Incomplete/duplicated top15 diagnostic')
        count=len(selected)
        if np.any(top[q,:count]<0) or np.any(top[q,count:]!=-1) or not np.isposinf(top_dist[q,count:]).all():
            raise ValueError('Top15 requires a contiguous valid prefix and -1/+inf tail')
        distances=top_dist[q,:count]
        if not np.isfinite(distances).all() or np.any(distances<0):
            raise ValueError('Selected squared distances must be finite and nonnegative')
        if not np.array_equal(np.lexsort((ri[selected],distances)),np.arange(count)):
            raise ValueError('Top15 must follow exact distance then stable-ID order')
        if np.any(ri[selected]==qi[q]):raise ValueError('Self in map diagnostic')
        if qfamily is not None and np.any(rfamily[selected]==qfamily[q]):raise ValueError('Family in map diagnostic')
        if qchart is not None and np.any(rchart[selected]!=qchart[q]):raise ValueError('Outside-window map diagnostic')
        if np.any(np.diff(recall[q,np.argsort(actual[q],kind='stable')])<-1e-12):raise ValueError('Nonmonotone recovery')
    if np.any(recall<0) or np.any(recall>coverage[:,None]+1e-12) or np.any(coverage>1+1e-12):raise ValueError('Mass decomposition failed')
    categories=np.column_stack((recall[:,0],recall[:,1]-recall[:,0],recall[:,2]-recall[:,1],coverage-recall[:,2],1-coverage))
    return dict(budgets=np.asarray(nominal,np.int64),
        budget_labels=np.asarray(['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct']),
        scaled_fractions=np.asarray([.0001,.001,.01]),requested_budget=requested,actual_budget=actual,
        budget_rounding_rule=budget_rounding_rule,
        budget_rounding='Registered rounding of fraction times full declared reference populationN, before base self/family exclusions and chart filtering; actual budget clipped to legal eligible view count.',
        eligible_reference_count=view,full_reference_count_after_base_exclusions=full,
        full_declared_reference_count=np.full(len(qi),len(ri),np.int64),
        requested_budget_over_full_reference_count=requested/len(ri),
        actual_budget_over_eligible_reference_count=actual/np.maximum(view[:,None],1),
        coverage=coverage,recall=recall,conditional_recall=conditional,excluded_mass=1-coverage,
        eligible_but_missed=coverage[:,None]-recall,rank_strictly_closer=strict,rank_tie_count=ties,
        rank_min_one_based=np.where(strict>=0,strict+1,-1),rank_max_one_based=np.where(strict>=0,strict+ties,-1),
        truth_offsets=offsets,truth_ids=tids,truth_weights=weights,categories_15_250_2000_beyond_excluded=categories,
        map_top15_reference_positions=top,map_top15_reference_ids=np.where(top>=0,ri[np.maximum(top,0)],-1),
        map_top15_distance_squared=top_dist,source_truth_scope=truth_scope,map_rank_backend=rank['backend'],
        metric='Exact FP64 coordinate-subtraction squared-distance ranks on saved coordinates; fractional boundary ties.',
        source_truth_identity=truth_identity(truth),
        original_truth_binding=json.loads(json.dumps(truth.get('original_truth_binding'),sort_keys=True,allow_nan=False)),
        registered_density_pair=json.loads(json.dumps(truth.get('registered_density_pair'),sort_keys=True,allow_nan=False)),
        source_truth_metric=truth.get('metric'),source_truth_backend=truth.get('backend'),
        source_truth_distance_arithmetic=truth.get('distance_arithmetic'),source_truth_tie_policy=truth.get('tie_policy'))
