"""UNADMITTED initial P3 full-view fractional-map-boundary severity.

Implements the frozen P3 additive severity, not P1's stable-ID diagnostic.
No scoring request, task admission, map selection or chart-union permission.
The supervised caller binds readers/maps and qualifies/measures the full
scorer before outcomes. Initial full-view P3 only; no atlas adaptation here.
"""
from __future__ import annotations

import math
import time
import numpy as np

from experiments.benchmark_20261019.metrics import _map_distance
from experiments.benchmark_20261019.truth import array_sha256
from .architecture_truth_v1 import canonical_block,ordered_distances,complete_truth_identity
from .architecture_profiles_v1 import score_from_rank
from .architecture_inverse_v1 import inverse_mass_thresholds


SOURCE_CHUNK_ROWS=16384
P3_TARGET_MASSES=(1.5,3.75,7.5,11.25,13.5)
SUPPORTED_SOURCE_POLICY=dict(k=15,metric='squared_l2_on_guarded_canonical_fp32',
    backend='architecture-streamed-numba-cpu-ordered-fp64-v1',
    distance_arithmetic='FP32 inputs promoted componentwise toFP64; first squared difference then ordered ascending-coordinate additions; fastmath=False,parallel=False,cache=False.',
    tie_policy='Exact FP64 equality; complete tied stable IDs retained; strict mass1 and boundary mass(15-strict_count)/tie_count; total denominator15.')


def severity(query_reader,reference_reader,query_map,reference_map,query_ids,reference_ids,truth,rank,*,
             query_families,reference_families,budget_rounding_rule,expected_dimension):
    """All map top15 boundary ties, weighted against source15 cutoff.

The full legal reference panel is scanned once in fixed16384-row chunks per
query. Only map-top15-support source rows are read, including every boundary
tie; pathological tie costs remain measured work, never truncated support.
"""
    began=time.monotonic();qm=np.asarray(query_map);rm=np.asarray(reference_map)
    qi=np.asarray(query_ids);ri=np.asarray(reference_ids);qf=np.asarray(query_families);rf=np.asarray(reference_families)
    if type(expected_dimension) is not int or expected_dimension not in (3,32):
        raise ValueError('Bind the registered P3 displayed3D or hidden32D profile explicitly')
    if (qi.ndim!=1 or ri.ndim!=1 or qf.shape!=qi.shape or rf.shape!=ri.shape or
        any(value.dtype!=np.int64 for value in (qi,ri,qf,rf)) or
        qm.ndim!=2 or rm.ndim!=2 or qm.shape!=(len(qi),expected_dimension) or rm.shape!=(len(ri),expected_dimension) or
        qm.dtype not in (np.dtype('float32'),np.dtype('float64')) or rm.dtype!=qm.dtype or
        not np.isfinite(qm).all() or not np.isfinite(rm).all()):
        raise ValueError('P3 requires exact int64 roles/families and finite maps matching the declared3D/32D profile')
    if (len(query_reader)!=len(qi) or len(reference_reader)!=len(ri) or
        len(query_reader.shape)!=2 or len(reference_reader.shape)!=2 or query_reader.shape[1]<1 or query_reader.shape[1]!=reference_reader.shape[1]):
        raise ValueError('Canonical source readers must match the bound map populations')
    if truth.get('scope')!='current_reference' or truth.get('complete_truth_identity')!=complete_truth_identity(truth):
        raise ValueError('Complete current-reference source truth required')
    if any(truth.get(key)!=value for key,value in SUPPORTED_SOURCE_POLICY.items()):
        raise ValueError('Severity requires this exact ordered-FP64 squared-L2 canonical-FP32 source producer policy')
    for key,value in [('query_ids_sha256',qi),('reference_ids_ordered_sha256',ri),
                      ('query_families_sha256',qf),('reference_families_sha256',rf)]:
        if truth[key]!=array_sha256(value):raise ValueError('Source truth roles/families differ')
    profile=score_from_rank(qi,ri,truth,rank,query_families=qf,reference_families=rf,
        truth_scope='current_reference',budget_rounding_rule=budget_rounding_rule)
    source_cutoffs=np.asarray(truth['cutoff'],np.float64)
    if source_cutoffs.shape!=qi.shape or not np.isfinite(source_cutoffs).all() or np.any(source_cutoffs<0):
        raise ValueError('Exact finite source15 cutoffs required')
    result=np.full(len(qi),np.nan,np.float64);strict_counts=np.zeros(len(qi),np.int64)
    boundary_counts=np.zeros(len(qi),np.int64);boundary_probability=np.full(len(qi),np.nan,np.float64)
    source_rows_read=0;map_rows_scanned=0
    for q in range(len(qi)):
        eligible=int(profile['eligible_reference_count'][q]);k=min(15,eligible)
        top=profile['map_top15_reference_positions'][q]
        selected=top[top>=0]
        if len(selected)!=k:raise ValueError('Map diagnostic does not contain the full available top15')
        if not k:
            if np.any((ri!=qi[q])&(rf!=qf[q])):raise ValueError('Empty rank view differs from the actual full view')
            continue
        actual_top=_map_distance(qm[q],rm[selected]);saved=profile['map_top15_distance_squared'][q][:k]
        if not np.array_equal(actual_top,saved):raise ValueError('Saved map cutoff differs from the actual coordinates')
        cutoff=float(actual_top[-1]);query=canonical_block(query_reader,np.asarray([q],np.int64),query_reader.shape[1])
        strict_sums=[];border_sums=[];strict_count=border_count=legal_count=0
        for begin in range(0,len(ri),SOURCE_CHUNK_ROWS):
            end=min(begin+SOURCE_CHUNK_ROWS,len(ri));positions=np.arange(begin,end,dtype=np.int64)
            legal=(ri[begin:end]!=qi[q])&(rf[begin:end]!=qf[q]);legal_count+=int(legal.sum())
            distances=_map_distance(qm[q],rm[begin:end]);map_rows_scanned+=end-begin
            inside=legal&(distances<cutoff);border=legal&(distances==cutoff)
            strict_count+=int(inside.sum());border_count+=int(border.sum())
            support=inside|border
            if not support.any():continue
            references=canonical_block(reference_reader,positions[support],query_reader.shape[1])
            source_distances=ordered_distances(query,references)[0];source_rows_read+=len(references)
            if not np.isfinite(source_distances).all() or np.any(source_distances<0):raise ValueError('Invalid source severity distance')
            excess=np.maximum(source_distances-source_cutoffs[q],0)
            selected_inside=inside[support]
            # Fixed reference order/chunks and explicit fsum aggregation.
            strict_sums.append(math.fsum(float(value) for value in excess[selected_inside]))
            border_sums.append(math.fsum(float(value) for value in excess[~selected_inside]))
        if legal_count!=eligible or not strict_count<k<=strict_count+border_count:
            raise ValueError('Full-view count/cutoff certificate differs from the rank producer')
        probability=(k-strict_count)/border_count
        result[q]=(math.fsum(strict_sums)+probability*math.fsum(border_sums))/k
        strict_counts[q]=strict_count;boundary_counts[q]=border_count;boundary_probability[q]=probability
    inverse=inverse_mass_thresholds(profile,P3_TARGET_MASSES)
    return dict(profile=profile,severity=result,map_top15_strict_count=strict_counts,
        map_top15_boundary_count=boundary_counts,map_boundary_probability=boundary_probability,
        inverse=inverse,identity=dict(source_truth=truth['complete_truth_identity'],
            map_dimension=expected_dimension,
            query_map_sha256=array_sha256(qm),reference_map_sha256=array_sha256(rm),
            source_chunk_rows=SOURCE_CHUNK_ROWS,source_metric=truth['metric'],
            source_arithmetic=truth['distance_arithmetic'],map_arithmetic=profile['metric']),
        source_rows_read=source_rows_read,map_rows_scanned=map_rows_scanned,
        elapsed_before_receipt_seconds=time.monotonic()-began,
        formula='sum_i P15(i)*max(source_squared_distance_i-source15_cutoff,0)/min(15,N_eligible); all map boundary ties; empty view undefined.',
        aggregation='FP64 source/map ordered squared-coordinate distance; fixed16384 reference-order chunks; math.fsum within each strict/boundary chunk and across chunk subtotals; one fractional boundary coefficient.',
        scope='Initial full-view P3 per-query arithmetic only; no uncertainty/gate decision, native serving qualification, measured admission or atlas interpretation.')


def p95_severity_flag(candidate,control):
    """Point flag only; paired family uncertainty is a separate obligation."""
    if any(type(value) not in (float,int) or not math.isfinite(value) or value<0 for value in (candidate,control)):
        raise ValueError('Defined finite nonnegative left empirical p95 values required')
    return dict(flag=candidate>1.1*control,absolute_difference=candidate-control,
        relative_change=None if control==0 else candidate/control-1,
        zero_control=control==0,
        scope='Point flag only, not a simultaneous confidence claim or scientific verdict.')
