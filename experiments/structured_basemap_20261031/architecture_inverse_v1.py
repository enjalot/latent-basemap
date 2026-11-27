"""UNADMITTED explicit stored-weight inverse-budget arithmetic.

The caller registers target masses and their scientific interpretation.
In particular, M4's full-recovery target needs a prospective reviewed rule
for non-dyadic source weights; this function does not supply that authority.
"""
from __future__ import annotations

import numpy as np


def inverse_mass_thresholds(profile,target_masses):
    """Smallest integer budget with the specified FP64 recovered mass.

No clipping, tolerance, renormalization, unreachable-budget substitution or
discarding queries. Reduction matches NumPy FP64 weighted recall. This is an
arithmetic primitive, not an assertion that FP64 full mass equals exact15.
"""
    targets=np.asarray(target_masses,np.float64)
    if targets.ndim!=1 or len(targets)==0 or not np.isfinite(targets).all() or np.any(targets<=0) or np.any(targets>15):
        raise ValueError('Nonempty finite positive target masses at most15 required')
    offsets=np.asarray(profile['truth_offsets']);weights=np.asarray(profile['truth_weights'])
    strict=np.asarray(profile['rank_strictly_closer']);ties=np.asarray(profile['rank_tie_count'])
    counts=np.asarray(profile['eligible_reference_count'])
    if (offsets.ndim!=1 or offsets.dtype!=np.int64 or len(offsets)!=len(counts)+1 or
        offsets[0]!=0 or offsets[-1]!=len(weights) or np.any(offsets[1:]<offsets[:-1]) or
        weights.ndim!=1 or weights.dtype!=np.float64 or not np.isfinite(weights).all() or
        np.any(weights<=0) or np.any(weights>1) or strict.shape!=weights.shape or ties.shape!=weights.shape or
        strict.dtype!=np.int64 or ties.dtype!=np.int64 or counts.ndim!=1 or counts.dtype!=np.int64 or
        np.any(counts<0) or np.any(strict<-1) or np.any(ties<0) or
        np.any((strict==-1)&(ties!=0)) or np.any((strict>=0)&(ties<1))):
        raise ValueError('Exact valid CSR/rank interval profile required')
    result=np.full((len(counts),len(targets)),np.inf,np.float64)
    full=np.zeros(len(counts),np.float64)
    for q,count in enumerate(counts):
        lo,hi=offsets[q:q+2];valid=strict[lo:hi]>=0
        if abs(float(np.sum(weights[lo:hi],dtype=np.float64))-15)>1e-10:
            raise ValueError('Each complete source-truth row must retain its original fractional mass15')
        w=weights[lo:hi][valid];s=strict[lo:hi][valid];t=ties[lo:hi][valid]
        if np.any(s>int(count)-t):raise ValueError('Rank interval exceeds the declared legal population')
        def mass(budget):
            return float(np.sum(w*np.clip((budget-s)/t,0,1),dtype=np.float64)) if len(w) else 0.
        full[q]=mass(int(count))
        for col,target in enumerate(targets):
            if full[q]<target:continue
            low=0;high=int(count)
            while low<high:
                middle=(low+high)//2
                if mass(middle)>=target:high=middle
                else:low=middle+1
            if mass(low)<target or (low>0 and mass(low-1)>=target):
                raise AssertionError('Inverse minimum-budget invariant failed')
            result[q,col]=low
    return dict(target_masses=targets.copy(),inverse_budgets=result,
        full_view_recovered_mass=full,unreachable=np.isposinf(result),
        arithmetic='Stored FP64 source weights times fractional map rank intervals; NumPy FP64 sum; exact >= comparison; no tolerance/clipping/renormalization.')
