"""UNADMITTED tail/cohort/source-excess diagnostics for architecture profiles.

These helpers extend the qualified-in-future exact rank profile; they do not
select maps, change retrieval, grant admission or establish source provenance.
Undefined diagnostics retain explicit population counts and NaN/inf arrays.
"""
from __future__ import annotations

import math
import numpy as np

from experiments.benchmark_20261019.truth import array_sha256
from .architecture_profiles_v1 import score_from_rank
from .architecture_truth_v1 import canonical_block,ordered_distances,complete_truth_identity


def integer_inverse_budgets(profile):
    """Minimum integer B for stored FP64 fractional mass, or +inf.

    Uses the same stored weights and NumPy FP64 credit reduction as recall.
    Binary search is over the complete legal view count, not the six reported
    budgets. Unreachable targets never become a clipped successful budget.
    """
    offsets=profile['truth_offsets'];weights=profile['truth_weights']
    strict=profile['rank_strictly_closer'];ties=profile['rank_tie_count']
    counts=profile['eligible_reference_count'];result=np.full((len(counts),2),np.inf,np.float64)
    for q,count in enumerate(counts):
        lo,hi=offsets[q:q+2];valid=strict[lo:hi]>=0
        w=weights[lo:hi][valid];s=strict[lo:hi][valid];t=ties[lo:hi][valid]
        def mass(budget):
            return float(np.sum(w*np.clip((budget-s)/t,0,1),dtype=np.float64)) if len(w) else 0.
        for col,target in enumerate((7.5,13.5)):
            if mass(int(count))<target:
                continue
            low=0;high=int(count)
            while low<high:
                middle=(low+high)//2
                if mass(middle)>=target:high=middle
                else:low=middle+1
            if mass(low)<target or (low>0 and mass(low-1)>=target):
                raise AssertionError('Inverse minimum-budget invariant failed')
            result[q,col]=low
    return result


def quantile(values,p):
    """Inverse empirical CDF including +inf; never interpolate infinities."""
    values=np.asarray(values,np.float64)
    if values.ndim!=1 or not 0<p<=1 or np.isnan(values).any() or np.isneginf(values).any():
        raise ValueError('One defined vector and0<p<=1 required')
    if len(values)==0:return None
    value=float(np.sort(values)[math.ceil(p*len(values))-1])
    return 'positive_infinity' if math.isinf(value) else value


def distribution(values):
    values=np.asarray(values,np.float64)
    if values.ndim!=1 or np.isneginf(values).any():
        raise ValueError('One vector without negative infinity required')
    defined=~np.isnan(values);finite=np.isfinite(values);valid=values[defined]
    total=len(values);mean=None if len(valid)==0 else ('positive_infinity' if np.isposinf(valid).any() else float(valid.mean()))
    return dict(total=total,defined=int(defined.sum()),undefined=int((~defined).sum()),finite=int(finite.sum()),
        positive_infinity=int(np.isposinf(values).sum()),mean_among_defined=mean,
        p50_among_defined=quantile(valid,.5),p95_among_defined=quantile(valid,.95),p99_among_defined=quantile(valid,.99),
        maximum_among_defined=None if len(valid)==0 else ('positive_infinity' if np.isposinf(valid).any() else float(valid.max())),
        conditional_finite_p50=quantile(values[finite],.5),
        finite_fraction_all_queries=float(finite.sum()/total) if total else None)


def source_excess(query_reader,reference_reader,profile,truth):
    """Diagnostic returned stable-ID top15; never used to rerank the map."""
    n=len(profile['coverage']);top=profile['map_top15_reference_positions']
    if len(query_reader)!=n or len(reference_reader)!=int(profile['full_declared_reference_count'][0]):
        raise ValueError('Canonical source readers do not match profile row counts')
    if len(query_reader.shape)!=2 or len(reference_reader.shape)!=2 or query_reader.shape[1]!=reference_reader.shape[1]:
        raise ValueError('Canonical source feature dimensions differ')
    base=np.asarray(truth['source_top15_mean_squared_distance'],np.float64)
    if base.shape!=(n,) or not np.isfinite(base).all() or np.any(base<0):
        raise ValueError('Complete finite source-top15 mean required')
    mean=np.full(n,np.nan,np.float64);count=np.zeros(n,np.int64);dimensions=query_reader.shape[1]
    for q in range(n):
        positions=top[q][top[q]>=0];count[q]=len(positions)
        if len(positions)!=15:
            continue
        queries=canonical_block(query_reader,np.asarray([q],np.int64),dimensions)
        references=canonical_block(reference_reader,positions,dimensions)
        distance=ordered_distances(queries,references)[0]
        if not np.isfinite(distance).all() or np.any(distance<0):
            raise ValueError('Nonfinite diagnostic source distance')
        mean[q]=float(np.sum(distance,dtype=np.float64)/15)
    ratio=np.full(n,np.nan,np.float64);valid=(base>0)&np.isfinite(mean)
    ratio[valid]=mean[valid]/base[valid]
    return dict(map_top15_source_mean_squared_distance=mean,source_top15_mean_squared_distance=base.copy(),
        map_top15_source_excess=mean-base,map_top15_source_mean_ratio=ratio,
        map_top15_returned_count=count,source_ratio_zero_denominator=base==0)


def common_cohorts(query_ids,truth,root_regions):
    """Within-panel fixed source quartiles and inherited R0 regions."""
    ids=np.asarray(query_ids,np.int64);n=len(ids);regions=np.asarray(root_regions)
    cutoff=np.asarray(truth['cutoff'],np.float64);boundary=np.asarray(truth['boundary_source_count'])
    if n==0 or len(np.unique(ids))!=n or cutoff.shape!=(n,) or not np.isfinite(cutoff).all() or np.any(cutoff<0):
        raise ValueError('Nonempty unique-ID panel with finite cutoff required')
    if regions.shape!=(n,) or regions.dtype.kind not in 'iu' or np.any(regions<0) or np.any(regions>=16):
        raise ValueError('Exact inherited R0 depth4 K16 region vector required')
    if boundary.shape!=(n,) or boundary.dtype.kind not in 'iu' or np.any(boundary<1):
        raise ValueError('Complete source-boundary tie counts required')
    order=np.lexsort((ids,cutoff));quartile=np.empty(n,np.int8)
    quartile[order]=(4*np.arange(n,dtype=np.int64)//n).astype(np.int8)
    return dict(source_radius_quartile=quartile,source_boundary_multiple=boundary>1,
        inherited_root_region=regions.astype(np.int64),
        identity=dict(query_ids_sha256=array_sha256(ids),cutoff_sha256=array_sha256(cutoff),
            boundary_counts_sha256=array_sha256(boundary),inherited_regions_sha256=array_sha256(regions),
            policy='Within panel rank by source cutoff then stable ID; quartile=floor(4*zero_based_rank/N). Regions supplied from frozen R0 depth4 tree; no candidate output enters a common cohort.'))


def complete_current_profile(query_reader,reference_reader,query_ids,reference_ids,truth,rank,*,
        query_families,reference_families,root_regions,query_charts=None,reference_charts=None,budget_rounding_rule):
    """Current-reference P1 profile extension, still requiring caller bindings.

    Fixed-original density truth needs its own registered producer adaptation;
    do not silently apply a current-reference provenance digest to that target.
    """
    if truth.get('scope')!='current_reference' or truth.get('complete_truth_identity')!=complete_truth_identity(truth):
        raise ValueError('Complete current-reference source-truth content binding required')
    for key,value in [('query_ids_sha256',query_ids),('reference_ids_ordered_sha256',reference_ids),
                      ('query_families_sha256',query_families),('reference_families_sha256',reference_families)]:
        if truth[key]!=array_sha256(np.asarray(value,np.int64)):
            raise ValueError('Full source truth differs from ordered profile roles/families')
    profile=score_from_rank(query_ids,reference_ids,truth,rank,query_families=query_families,
        reference_families=reference_families,query_charts=query_charts,reference_charts=reference_charts,
        truth_scope='current_reference',budget_rounding_rule=budget_rounding_rule)
    inverse=integer_inverse_budgets(profile)
    profile.update(inverse_budget_50_90=inverse,zero_recovery=profile['recall']==0,
        coverage_below_half=profile['coverage']<.5,**source_excess(query_reader,reference_reader,profile,truth))
    cohorts=common_cohorts(query_ids,truth,root_regions)
    for key in ('source_radius_quartile','source_boundary_multiple','inherited_root_region'):
        profile[key]=cohorts[key]
    summary=dict(complete_source_truth_identity=truth['complete_truth_identity'],cohorts=cohorts['identity'],
        inverse_policy='Minimum integer budget meeting stored FP64 fractional mass7.5/13.5 under the same reduction as recall; unreachable is+inf. Full-distribution summaries include infinity. No clipped success or query replacement.',
        source_excess_policy='Diagnostic stable-ID top15 list only; fewer than15 returned points makes mean/excess/ratio undefined; zero source denominator makes ratio undefined. Source ordered distances and NumPy FP64 mean; no source reranking.',
        uncertainty='These are descriptive per-family distributions. Registered paired uncertainty is computed separately.',
        populations={})
    masks={'all':np.ones(len(query_ids),bool)}
    masks.update({'source_radius_q'+str(i+1):cohorts['source_radius_quartile']==i for i in range(4)})
    masks.update({'source_boundary_single':~cohorts['source_boundary_multiple'],
                  'source_boundary_multiple':cohorts['source_boundary_multiple']})
    masks.update({'R0_region_'+str(i):cohorts['inherited_root_region']==i for i in range(16)})
    for name,mask in masks.items():
        scalar={key:distribution(profile[key][mask]) for key in ('coverage','excluded_mass','eligible_reference_count',
            'map_top15_source_excess','map_top15_source_mean_ratio')}
        per_budget={key:[distribution(profile[key][mask,col]) for col in range(6)] for key in
            ('recall','conditional_recall','eligible_but_missed','zero_recovery')}
        summary['populations'][name]=dict(queries=int(mask.sum()),scalar=scalar,per_budget=per_budget,
            inverse50=distribution(inverse[mask,0]),inverse90=distribution(inverse[mask,1]))
    return profile,summary
