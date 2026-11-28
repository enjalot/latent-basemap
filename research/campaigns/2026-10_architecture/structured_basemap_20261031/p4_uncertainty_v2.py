"""UNINSTALLED P4 paired-family intervals, with fixed target/fallback allocations.

No outcomes, cohort selection or admission. One shared 4096-family draw stream
serves all registered maps, reference tiers, checkpoints and contrasts.
"""
from __future__ import annotations
import copy
import hashlib
import math
import numpy as np
from experiments.benchmark_20261019.truth import array_sha256

RESAMPLES=65536
SEED=2026110142


class FamilyDraws:
    def __init__(self,query_ids,families,*,batch_rows=128):
        ids=np.asarray(query_ids);families=np.asarray(families)
        if (ids.shape!=(4096,) or families.shape!=(4096,) or ids.dtype!=np.int64 or families.dtype!=np.int64
            or len(np.unique(ids))!=4096 or len(np.unique(families))!=4096
            or type(batch_rows) is not int or not 1<=batch_rows<=128):
            raise ValueError('Exact4096 distinct ordered query families and bounded chunks required')
        self.ids=ids.copy();self.families=families.copy();self.batch_rows=batch_rows
        self.rng=np.random.Generator(np.random.PCG64(SEED));self.initial_state=copy.deepcopy(self.rng.bit_generator.state)
        self.generated=0;self.started=False;self.digest=hashlib.sha256(b'P4-replicate-major-i64le-4096-v1\0')

    def batches(self):
        if self.started:raise RuntimeError('One shared draw stream cannot be restarted')
        self.started=True
        while self.generated<RESAMPLES:
            start=self.generated;n=min(self.batch_rows,RESAMPLES-start);counts=np.empty((n,4096),np.int32)
            for row in range(n):
                indices=self.rng.integers(0,4096,size=4096,dtype=np.int64)
                self.digest.update(indices.astype('<i8',copy=False).tobytes())
                counts[row]=np.bincount(indices,minlength=4096).astype(np.int32);self.generated+=1
            yield start,counts

    def record(self):
        return dict(seed=SEED,generator='NumPy PCG64',numpy_version=np.__version__,generated=self.generated,
            initial_state=copy.deepcopy(self.initial_state),final_state=copy.deepcopy(self.rng.bit_generator.state),
            draw_sha256=self.digest.hexdigest(),query_ids_sha256=array_sha256(self.ids),
            families_sha256=array_sha256(self.families),
            scope='Shared draws only; every registered block needs a separate completed result.')


def higher(values,p,counts=None):
    """Higher quantile at sorted zero-based ceil(p*(N-1)), with multiplicity."""
    values=np.asarray(values,np.float64)
    if values.ndim!=1 or not len(values) or not 0<=p<=1 or np.isnan(values).any():raise ValueError('Nonempty non-NaN quantile values required')
    n=len(values);order=np.argsort(values,kind='stable');position=math.ceil(p*(n-1))
    if counts is None:return float(values[order[position]])
    counts=np.asarray(counts)
    if (counts.ndim!=2 or counts.shape[1]!=n or counts.dtype.kind not in 'iu' or np.any(counts<0)
        or np.any(counts.sum(1,dtype=np.int64)!=n)):
        raise ValueError('Every bootstrap row keeps exactly N query occurrences')
    cumulative=np.cumsum(counts[:,order],axis=1,dtype=np.int64)
    return values[order[np.argmax(cumulative>position,axis=1)]]


def profile_statistics(profile,counts=None):
    recall=np.asarray(profile['recall'],np.float64);excess=np.asarray(profile['source_excess'],np.float64)
    relation=np.asarray(profile['relation_loss'],np.float64);n=len(recall)
    if (not n or recall.shape!=(n,6) or excess.shape!=(n,) or relation.shape!=(n,)
        or not np.isfinite(recall).all() or np.any(recall<0) or np.any(recall>1+1e-12)
        or np.any(relation<0)):
        raise ValueError('Complete six-budget/excess/relation profile required')
    is_point=counts is None
    if is_point:counts=np.ones((1,n),np.int32)
    counts=np.asarray(counts)
    if (counts.ndim!=2 or counts.shape[1]!=n or counts.dtype.kind not in 'iu' or np.any(counts<0)
        or np.any(counts.sum(1,dtype=np.int64)!=n)):
        raise ValueError('Invalid paired query multiplicities')
    data=np.column_stack((recall,recall==0,excess,relation)).astype(np.float64)
    # A query population with a nonfinite indispensable mean remains unresolved;
    # zero multiplicities never turn 0*inf into an accidentally usable block.
    means=np.full((len(counts),14),np.nan,np.float64)
    weights=np.asarray(counts,np.float64)
    for column in range(14):
        values=data[:,column]
        if np.isfinite(values).all():
            if is_point or np.all(values==values[0]):
                means[:,column]=math.fsum(float(v) for v in values)/n
            else:means[:,column]=weights@values/n
    percentile=np.full(len(counts),np.nan) if np.isnan(excess).any() else higher(excess,.95,counts)
    return np.column_stack((means,percentile))


def absolute_statistics(candidate,control):
    a=np.asarray(candidate,np.float64);b=np.asarray(control,np.float64)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=15:raise ValueError('Paired15-statistic arrays required')
    return a[:,:14]-b[:,:14]


def simultaneous_interval(point,replicates,*,block_count):
    point=np.asarray(point,np.float64);samples=np.asarray(replicates,np.float64)
    if type(block_count) is not int or block_count not in (10,20) or point.shape not in ((14,),(2,)) or samples.shape!=(RESAMPLES,len(point)):
        raise ValueError('Exact complete P4 interval block/allocation required')
    alpha=.025/block_count
    result=dict(point=[float(v) if np.isfinite(v) else None for v in point],attempted_resamples=RESAMPLES,
        endpoints=len(point),block_count=block_count,alpha_block=alpha,point_sha256=array_sha256(point),
        replicates_sha256=array_sha256(samples))
    if not np.isfinite(point).all() or not np.isfinite(samples).all():
        return dict(result,status='unresolved',reason='nonfinite_indispensable_point_or_attempted_replicate')
    constant=np.all(samples==point,axis=0)
    with np.errstate(all='ignore'):
        sd=np.asarray([np.std(np.ascontiguousarray(samples[:,j]),ddof=1) for j in range(len(point))],np.float64)
        sd[constant]=0.
        if not np.isfinite(sd).all() or np.any((sd==0)&~constant):
            return dict(result,status='unresolved',reason='nonconstant_zero_or_nonfinite_sample_sd')
        varying=~constant
        maxima=np.max(np.abs(samples[:,varying]-point[varying])/sd[varying],axis=1) if varying.any() else np.zeros(RESAMPLES)
        if not np.isfinite(maxima).all():return dict(result,status='unresolved',reason='nonfinite_standardized_deviation')
        order=min(RESAMPLES-1,max(0,math.ceil((1-alpha)*(RESAMPLES+1))-1))
        critical=float(np.partition(maxima,order)[order]);radius=critical*sd
        lower=point-radius;upper=point+radius
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():return dict(result,status='unresolved',reason='nonfinite_interval')
    return dict(result,status='computed',sd=sd.tolist(),critical=critical,critical_order_zero_based=order,
        lower=lower.tolist(),upper=upper.tolist(),constant_endpoints=constant.tolist(),
        scope='Conditional paired-family approximate block-simultaneous inference; no independent fit replication or finite-sample coverage claim.')


def relative_interval(candidate_point,control_point,candidate_samples,control_samples,*,block_count):
    if type(block_count) is not int or block_count not in (10,20):raise ValueError('Exact P4 target/fallback relative allocation required')
    a=np.asarray(candidate_point,np.float64);b=np.asarray(control_point,np.float64)
    aa=np.asarray(candidate_samples,np.float64);bb=np.asarray(control_samples,np.float64)
    if a.shape!=(15,) or b.shape!=(15,) or aa.shape!=(RESAMPLES,15) or bb.shape!=aa.shape:
        raise ValueError('Complete paired P4 query statistics required')
    columns=[13,14];a=a[columns];b=b[columns];aa=aa[:,columns];bb=bb[:,columns]
    valid=np.isfinite(aa)&np.isfinite(bb)&(bb>0);point_valid=np.isfinite(a)&np.isfinite(b)&(b>0)
    ratios=np.full_like(aa,np.nan);point=np.full(2,np.nan)
    with np.errstate(all='ignore'):
        np.divide(aa,bb,out=ratios,where=valid);ratios-=1.
        np.divide(a,b,out=point,where=point_valid);point-=1.
    qualification=dict(attempted_resamples=RESAMPLES,denominators=['mean_relation_loss','p95_source_excess'],
        point_valid=point_valid.tolist(),invalid_attempted_denominators_or_numerators=(~valid).sum(0).tolist(),
        nonfinite_attempted_ratios=(~np.isfinite(ratios)).sum(0).tolist(),attempted_ratios_sha256=array_sha256(ratios))
    if not point_valid.all() or not valid.all() or not np.isfinite(point).all() or not np.isfinite(ratios).all():
        return dict(status='unresolved',reason='complete_two_endpoint_relative_denominator_gate',qualification=qualification,
            block_count=block_count,alpha_block=.025/block_count,allocation='No dropping, redraw or redistribution; retain every attempted result.')
    return dict(simultaneous_interval(point,ratios,block_count=block_count),qualification=qualification)
