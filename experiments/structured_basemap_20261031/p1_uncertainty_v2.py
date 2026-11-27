"""UNADMITTED successor: canonical contiguous-column FP64 sample SD.

The supervised scoring caller must bind every profile, registered block and
ordered role. These primitives neither choose contrasts nor grant admission.
No state/checkpoint substitution, discarded resample or multiplicity transfer.
"""
from __future__ import annotations

import copy
import hashlib
import math
import numpy as np

from experiments.benchmark_20261019.truth import array_sha256

RESAMPLES=65536
SEED=27310031
BUDGETS=('B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct')
ABSOLUTE_ENDPOINTS=('coverage_difference','control_excluded_mass_E',
    *('recall_difference_'+b for b in BUDGETS),
    *('zero_recovery_difference_'+b for b in BUDGETS),
    'mean_payload_ratio','p95_payload_ratio','p99_payload_ratio')


def integer_vector(value,size,name):
    raw=np.asarray(value)
    if raw.shape!=(size,) or raw.dtype.kind not in 'iu':raise ValueError('Invalid '+name)
    if raw.dtype.kind=='u' and raw.max()>np.iinfo(np.int64).max:raise ValueError('Unsigned identity overflow')
    return np.array(raw,dtype=np.int64,copy=True)


class FamilyDraws:
    """Replicate-major PCG64 draws, independent of processing chunk size.

    Each replicate draws512,1536,512 family positions in that fixed order.
    The first512 draws are shared by clean and unseen_fitted. This is one
    stream for the whole card; consumers must reuse each batch across maps.
    """
    def __init__(self,panels,*,batch_rows):
        if set(panels)!={'clean','fitted','unseen_fitted'} or type(batch_rows) is not int or not 1<=batch_rows<=256:
            raise ValueError('Exact P1 panel set and bounded chunk required')
        self.batch_rows=batch_rows;self.panels={}
        for name,n in [('clean',2048),('fitted',512),('unseen_fitted',512)]:
            p=panels[name]
            ids=integer_vector(p['query_ids'],n,name+' IDs');families=integer_vector(p['families'],n,name+' families')
            if len(np.unique(ids))!=n or len(np.unique(families))!=n:raise ValueError('One distinct family per query required')
            self.panels[name]=dict(query_ids=ids,families=families)
        for key in ('query_ids','families'):
            if not np.array_equal(self.panels['clean'][key][:512],self.panels['unseen_fitted'][key]):
                raise ValueError('Shared query/family identities differ')
            if len(np.unique(np.r_[self.panels['clean'][key],self.panels['fitted'][key]]))!=2560:
                raise ValueError('Unexpected identity/family overlap between strata')
        self.rng=np.random.Generator(np.random.PCG64(SEED));self.initial_state=copy.deepcopy(self.rng.bit_generator.state)
        self.generated=0;self.started=False;self.digest=hashlib.sha256(b'P1-replicate-major-i64le-512-1536-512-v1\0')

    def batches(self):
        if self.started:raise RuntimeError('One bootstrap draw stream cannot be restarted implicitly')
        self.started=True
        while self.generated<RESAMPLES:
            start=self.generated;n=min(self.batch_rows,RESAMPLES-start)
            counts=[np.empty((n,size),np.int32) for size in (512,1536,512)]
            for row in range(n):
                for part,size in enumerate((512,1536,512)):
                    indices=self.rng.integers(0,size,size=size,dtype=np.int64)
                    self.digest.update(indices.astype('<i8',copy=False).tobytes())
                    counts[part][row]=np.bincount(indices,minlength=size).astype(np.int32)
                self.generated+=1
            yield start,dict(clean=np.concatenate(counts[:2],axis=1),unseen_fitted=counts[0],fitted=counts[2])

    def record(self):
        return dict(generator='NumPy PCG64',numpy_version=np.__version__,seed=SEED,
            initial_state=copy.deepcopy(self.initial_state),final_state=copy.deepcopy(self.rng.bit_generator.state),
            generated_replicates=self.generated,required_replicates=RESAMPLES,draws_sha256=self.digest.hexdigest(),
            draw_encoding='Replicate-major, strata512/1536/512; each draw vector contiguous signed little-endian64 positions; one fixed domain prefix.',
            generated_not_scored='Draw generation is not proof that every registered statistic was evaluated; the caller must bind each block completion separately.',
            panel_identities={name:{key:array_sha256(value) for key,value in p.items()} for name,p in self.panels.items()})


def profile_statistics(profile,counts=None):
    """C, sixR, sixzero fractions, mean/p95/p99 legal query payload."""
    coverage=np.asarray(profile['coverage'],np.float64);recall=np.asarray(profile['recall'],np.float64)
    payload=np.asarray(profile['eligible_reference_count'])
    n=len(coverage)
    if n==0 or coverage.shape!=(n,) or recall.shape!=(n,6) or payload.shape!=(n,) or payload.dtype.kind not in 'iu':
        raise ValueError('Complete scalar/six-budget profile required')
    if (not np.isfinite(coverage).all() or not np.isfinite(recall).all() or np.any(coverage<0) or
        np.any(coverage>1+1e-12) or np.any(recall<0) or np.any(recall>coverage[:,None]+1e-12) or np.any(payload<0)):
        raise ValueError('Nonfinite or invalid profile mass/payload')
    if counts is None:counts=np.ones((1,n),np.int32)
    counts=np.asarray(counts)
    if counts.ndim!=2 or counts.shape[1]!=n or counts.dtype.kind not in 'iu' or np.any(counts<0) or np.any(counts>n) or np.any(counts.sum(1,dtype=np.int64)!=n):
        raise ValueError('Every paired bootstrap count row must retain its fixed panel size')
    data=np.column_stack((coverage,recall,recall==0,payload)).astype(np.float64)
    means=np.asarray(counts,np.float64)@data/n
    order=np.argsort(payload,kind='stable');ordered=payload[order]
    cumulative=np.cumsum(counts[:,order],axis=1,dtype=np.int64)
    quantiles=np.column_stack([ordered[np.argmax(cumulative>=math.ceil(p*n),axis=1)] for p in (.95,.99)])
    result=np.column_stack((means,quantiles))
    if result.shape!=(len(counts),16) or not np.isfinite(result).all():raise ValueError('Undefined panel statistic')
    return result


def absolute_statistics(candidate,control):
    candidate=np.asarray(candidate,np.float64);control=np.asarray(control,np.float64)
    if candidate.ndim!=2 or candidate.shape!=control.shape or candidate.shape[1]!=16:
        raise ValueError('Paired panel statistic shapes differ')
    result=np.full((len(candidate),17),np.nan,np.float64)
    result[:,0]=candidate[:,0]-control[:,0];result[:,1]=1-control[:,0]
    result[:,2:14]=candidate[:,1:13]-control[:,1:13]
    good=control[:,13:16]>0
    with np.errstate(all='ignore'):
        np.divide(candidate[:,13:16],control[:,13:16],out=result[:,14:17],where=good)
    return result


def simultaneous_interval(point,replicates,*,block_count):
    """Fixed .025/number-of-blocks centered max-standardized interval."""
    point=np.asarray(point,np.float64);replicates=np.asarray(replicates,np.float64)
    if type(block_count) is not int or block_count<1 or point.ndim!=1 or not 1<=len(point)<=17 or replicates.shape!=(RESAMPLES,len(point)):
        raise ValueError('Exact complete registered block dimensions/count required')
    basic=dict(attempted_resamples=RESAMPLES,endpoints=len(point),block_count=block_count,
        alpha_block=.025/block_count,point=[float(v) if np.isfinite(v) else None for v in point],
        point_sha256=array_sha256(point),replicates_sha256=array_sha256(replicates))
    if not np.isfinite(point).all() or not np.isfinite(replicates).all():
        return dict(basic,status='unresolved',reason='nonfinite_indispensable_point_or_attempted_replicate',
            nonfinite_point_count=int((~np.isfinite(point)).sum()),nonfinite_replicate_count=int((~np.isfinite(replicates)).sum()))
    constant=np.all(replicates==replicates[0],axis=0)
    if np.any(constant&(replicates[0]!=point)):
        return dict(basic,status='unresolved',reason='constant_replicates_differ_from_point',constant_mismatch_count=int((constant&(replicates[0]!=point)).sum()))
    with np.errstate(all='ignore'):
        # Reduce every endpoint over one contiguous FP64 vector, fixing the
        # memory-order-dependent reduction seen in the original C-axis path.
        sd=np.asarray([np.std(np.ascontiguousarray(replicates[:,j]),ddof=1)
            for j in range(replicates.shape[1])],dtype=np.float64);sd[constant]=0.
        if not np.isfinite(sd).all() or np.any((sd==0)&~constant):
            return dict(basic,status='unresolved',reason='undefined_or_degenerate_sample_standard_deviation')
        varying=sd>0
        maximum=np.max(np.abs(replicates[:,varying]-point[varying])/sd[varying],axis=1) if varying.any() else np.zeros(RESAMPLES)
        if not np.isfinite(maximum).all():return dict(basic,status='unresolved',reason='nonfinite_standardized_deviation')
        order=math.ceil((1-.025/block_count)*RESAMPLES)-1
        critical=float(np.partition(maximum,order)[order]);radius=critical*sd
        lower=point-radius;upper=point+radius
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        return dict(basic,status='unresolved',reason='nonfinite_interval')
    return dict(basic,status='computed',sd=sd.tolist(),critical=critical,critical_order_zero_based=order,
        lower=lower.tolist(),upper=upper.tolist(),constant_endpoints=constant.tolist(),
        sd_arithmetic='NumPy FP64 sample std ddof1 over a canonical contiguous endpoint column; exact constant columns have mathematical sd0 after checking equality to the point. No epsilon, clipping or discarded replicate.',
        scope='Approximate bootstrap block-simultaneous inference with fixed per-card Bonferroni allocation; no finite-sample coverage or independent-fit replication claim.')


def relative_interval(point_absolute,replicate_absolute,absolute_interval,*,block_count,absolute_block_count):
    """Relative excluded-mass recovery only after its complete denominator gate."""
    point=np.asarray(point_absolute,np.float64);replicates=np.asarray(replicate_absolute,np.float64)
    if point.shape!=(17,) or replicates.shape!=(RESAMPLES,17):raise ValueError('Corresponding complete absolute block required')
    if type(absolute_block_count) is not int or type(block_count) is not int or {94:18,45:9}.get(absolute_block_count)!=block_count:
        raise ValueError('Exact R1 or R4 absolute/relative multiplicity counts required')
    valid=np.isfinite(replicates[:,0])&np.isfinite(replicates[:,1])&(replicates[:,1]>0)
    ratios=np.full(RESAMPLES,np.nan,np.float64)
    with np.errstate(all='ignore'):
        np.divide(replicates[:,0],replicates[:,1],out=ratios,where=valid)
    point_valid=bool(np.isfinite(point[:2]).all() and point[1]>1e-8)
    interval_valid=bool(absolute_interval.get('status')=='computed' and
        absolute_interval.get('block_count')==absolute_block_count and
        absolute_interval.get('alpha_block')==.025/absolute_block_count and
        absolute_interval.get('endpoints')==17 and absolute_interval.get('attempted_resamples')==RESAMPLES and
        absolute_interval.get('point')==point.tolist() and
        absolute_interval.get('replicates_sha256')==array_sha256(replicates) and
        np.isfinite(absolute_interval['lower'][1]) and
        absolute_interval['lower'][1]>1e-8)
    all_valid=bool(valid.all() and np.isfinite(ratios).all())
    qualification=dict(point_denominator_qualified=point_valid,simultaneous_denominator_qualified=interval_valid,
        expected_absolute_blocks=absolute_block_count,expected_relative_blocks=block_count,
        all_attempted_ratios_qualified=all_valid,attempted_resamples=RESAMPLES,
        invalid_denominator_or_numerator_count=int((~valid).sum()),nonfinite_ratio_count=int((~np.isfinite(ratios)).sum()),
        attempted_ratios_sha256=array_sha256(ratios))
    if not (point_valid and interval_valid and all_valid):
        return dict(status='unresolved',reason='relative_denominator_gate',qualification=qualification,
            allocation='Fixed registered block alpha remains unspent; no removal, discard, redraw or reallocation.')
    return dict(simultaneous_interval(np.asarray([point[0]/point[1]]),ratios[:,None],block_count=block_count),qualification=qualification)
