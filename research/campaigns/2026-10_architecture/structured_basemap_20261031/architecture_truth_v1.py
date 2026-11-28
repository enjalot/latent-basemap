"""UNADMITTED streamed source truth with ordered FP64 distances.

Only an admitted, source-bound caller may provide canonical row readers and
role/family identities. This is a new truth arithmetic policy, not a silent
reuse of the predecessor's GPU-dot or FP32 truth. Numerical parity, source
reader integrity and complete intended-population cost remain prerequisites.
"""
from __future__ import annotations

import hashlib
import json
import time
import numpy as np
from numba import njit

from experiments.benchmark_20261019.truth import array_sha256
from .architecture_rank_v1 import validate_architecture_truth,truth_identity


def complete_truth_identity(truth):
    """Bind producer arrays and provenance, separately from rank-only identity.

    This authenticates content against a caller's frozen record; it does not
    independently certify that the declared source provenance is truthful.
    Wall-clock measurements are deliberately outside the scientific identity.
    """
    array_keys=('offsets','ids','weights','eligible_counts','cutoff',
        'source_distances_squared','strict_source_count','boundary_source_count',
        'source_top15_mean_squared_distance')
    metadata_keys=('k','metric','backend','distance_arithmetic','tie_policy','scope',
        'query_ids_sha256','reference_ids_set_sha256','reference_ids_ordered_sha256',
        'query_families_sha256','reference_families_sha256','provenance',
        'query_batch_rows','reference_chunk_rows','maximum_tied_entries',
        'source_mean_arithmetic')
    arrays={key:dict(sha256=array_sha256(np.asarray(truth[key])),
        dtype=np.asarray(truth[key]).dtype.str,shape=list(np.asarray(truth[key]).shape)) for key in array_keys}
    encoded=json.dumps(dict(arrays=arrays,metadata={key:truth[key] for key in metadata_keys}),
        sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


@njit(cache=False,fastmath=False,parallel=False)
def ordered_distances(queries,references):
    """No dot-product identity, reassociation, parallel reduction or FMA flag."""
    result=np.empty((len(queries),len(references)),np.float64)
    for q in range(len(queries)):
        for r in range(len(references)):
            delta=np.float64(references[r,0])-np.float64(queries[q,0])
            total=delta*delta
            for d in range(1,queries.shape[1]):
                delta=np.float64(references[r,d])-np.float64(queries[q,d])
                total=total+delta*delta
            result[q,r]=total
    return result


def integer_ids(values,length,name):
    values=np.asarray(values)
    if values.shape!=(length,) or values.dtype.kind not in 'iu':
        raise ValueError(name+' must be one aligned integer vector')
    if values.dtype.kind=='u' and len(values) and values.max()>np.iinfo(np.int64).max:
        raise ValueError(name+' exceeds signed stable-ID representation')
    return np.asarray(values,np.int64)


def canonical_block(reader,positions,dimensions):
    values=np.asarray(reader[positions])
    if values.shape!=(len(positions),dimensions) or values.dtype!=np.float32 or not np.isfinite(values).all():
        raise ValueError('A canonical finite FP32 row block with the exact shape is required')
    # A caller may reuse one gather buffer across its query and reference
    # readers. The retained query tile must survive the next reader call.
    # Charge this owned copy in the caller's measured peak working set.
    return np.array(values,dtype=np.float32,order='C',copy=True)


def build_truth(query_reader,reference_reader,query_ids,reference_ids,query_families,reference_families,
                *,provenance,query_batch_rows,reference_chunk_rows,maximum_tied_entries):
    """One exhaustive reference pass per query block; retain complete ties.

    Kept distances have a monotonically decreasing kth threshold. Discarding
    a value above that threshold cannot discard a final nearest neighbor.
    A bound on intermediate tied entries is explicit: exceeding it stops
    qualification/production without truncating truth or changing queries.
    This trades repeated canonical reader passes for a bounded working set.
    """
    for value,name in [(query_batch_rows,'query_batch_rows'),(reference_chunk_rows,'reference_chunk_rows'),
                       (maximum_tied_entries,'maximum_tied_entries')]:
        if type(value) is not int or value<=0:raise ValueError('Positive fixed integer '+name+' required')
    if query_batch_rows>32 or reference_chunk_rows>20000:
        raise ValueError('Unregistered source-truth tile exceeds32 queries or20000 references')
    if (len(query_reader.shape)!=2 or len(reference_reader.shape)!=2 or
        query_reader.shape[1]!=reference_reader.shape[1] or query_reader.shape[1]<1 or
        len(query_reader)==0 or len(reference_reader)<15):raise ValueError('Compatible nonempty source roles required')
    qi=integer_ids(query_ids,len(query_reader),'query IDs');ri=integer_ids(reference_ids,len(reference_reader),'reference IDs')
    qf=integer_ids(query_families,len(qi),'query families');rf=integer_ids(reference_families,len(ri),'reference families')
    if len(np.unique(qi))!=len(qi) or len(np.unique(ri))!=len(ri):raise ValueError('Stable IDs must be unique within each role')
    if not isinstance(provenance,dict) or not provenance:raise ValueError('Frozen source/role/family/normalization provenance required')
    # Deep-copy only JSON metadata so later caller changes cannot mutate truth.
    provenance=json.loads(json.dumps(provenance,sort_keys=True,allow_nan=False))
    order=np.argsort(ri,kind='stable');sorted_ids=ri[order];positions=np.searchsorted(sorted_ids,qi)
    found=positions<len(ri);found &= sorted_ids[np.minimum(positions,len(ri)-1)]==qi
    if np.any(rf[order[positions[found]]]!=qf[found]):raise ValueError('Stable ID has conflicting family assignment')
    del order,sorted_ids,positions,found
    started=time.monotonic();read_seconds=distance_seconds=selection_seconds=0.
    output_ids=[];output_weights=[];output_distances=[];offsets=[0]
    eligible=np.zeros(len(qi),np.int64);cutoff=np.empty(len(qi),np.float64)
    strict_counts=np.empty(len(qi),np.int64);boundary_counts=np.empty(len(qi),np.int64)
    source_top15_mean=np.empty(len(qi),np.float64);peak_kept=0;distance_pairs=0;dimensions=query_reader.shape[1]
    for qb in range(0,len(qi),query_batch_rows):
        qe=min(qb+query_batch_rows,len(qi));t=time.monotonic()
        queries=canonical_block(query_reader,np.arange(qb,qe,dtype=np.int64),dimensions);read_seconds+=time.monotonic()-t
        ids=[np.empty(0,np.int64) for _ in range(qe-qb)]
        distances=[np.empty(0,np.float64) for _ in range(qe-qb)]
        for rb in range(0,len(ri),reference_chunk_rows):
            re=min(rb+reference_chunk_rows,len(ri));t=time.monotonic()
            references=canonical_block(reference_reader,np.arange(rb,re,dtype=np.int64),dimensions);read_seconds+=time.monotonic()-t
            t=time.monotonic();matrix=ordered_distances(queries,references);distance_seconds+=time.monotonic()-t
            distance_pairs+=(qe-qb)*(re-rb)
            if not np.isfinite(matrix).all() or np.any(matrix<0):raise ValueError('Nonfinite ordered source distance')
            t=time.monotonic()
            for local,q in enumerate(range(qb,qe)):
                legal=(ri[rb:re]!=qi[q])&(rf[rb:re]!=qf[q]);eligible[q]+=int(legal.sum())
                candidate_dist=matrix[local,legal];candidate_ids=ri[rb:re][legal]
                # Only values no larger than the existing cutoff can survive.
                if len(distances[local])>=15:
                    old_cutoff=float(distances[local].max());keep=candidate_dist<=old_cutoff
                    candidate_dist=candidate_dist[keep];candidate_ids=candidate_ids[keep]
                joined=np.concatenate((distances[local],candidate_dist));joined_ids=np.concatenate((ids[local],candidate_ids))
                if len(joined)>=15:
                    threshold=float(np.partition(joined,14)[14]);keep=joined<=threshold
                    joined=joined[keep];joined_ids=joined_ids[keep]
                distances[local]=joined;ids[local]=joined_ids
                kept=offsets[-1]+sum(len(v) for v in ids)
                peak_kept=max(peak_kept,kept)
                if kept>maximum_tied_entries:raise RuntimeError('Complete source-tie working set exceeds its registered bound; no truncated truth returned')
            selection_seconds+=time.monotonic()-t
            del references,matrix
        for local,q in enumerate(range(qb,qe)):
            if eligible[q]<15 or len(ids[local])<15:
                raise ValueError('Query has fewer than15 legal source references; source truth is undefined')
            row_d=distances[local];row_i=ids[local];threshold=float(np.partition(row_d,14)[14])
            strict=row_d<threshold;boundary=row_d==threshold
            ns=int(strict.sum());nt=int(boundary.sum())
            if not (0<=ns<15 and nt>=15-ns and np.all(strict|boundary)):
                raise AssertionError('Progressive exact top15 threshold failed')
            weights=np.where(strict,1.,(15-ns)/nt).astype(np.float64)
            selected=np.lexsort((row_i,row_d));row_i=row_i[selected];row_d=row_d[selected];weights=weights[selected]
            if abs(float(weights.sum())-15)>1e-10:raise ValueError('Unresolved FP64 truth mass beyond accepted sum tolerance')
            output_ids.append(row_i);output_distances.append(row_d);output_weights.append(weights);offsets.append(offsets[-1]+len(row_i))
            cutoff[q]=threshold;strict_counts[q]=ns;boundary_counts[q]=nt
            source_top15_mean[q]=float(np.sum(row_d*weights,dtype=np.float64)/15)
    result=dict(offsets=np.asarray(offsets,np.int64),ids=np.concatenate(output_ids),weights=np.concatenate(output_weights),
        source_distances_squared=np.concatenate(output_distances),eligible_counts=eligible,cutoff=cutoff,
        strict_source_count=strict_counts,boundary_source_count=boundary_counts,source_top15_mean_squared_distance=source_top15_mean,
        k=15,metric='squared_l2_on_guarded_canonical_fp32',backend='architecture-streamed-numba-cpu-ordered-fp64-v1',
        distance_arithmetic='FP32 inputs promoted componentwise toFP64; first squared difference then ordered ascending-coordinate additions; fastmath=False,parallel=False,cache=False.',
        source_mean_arithmetic='NumPy FP64 sum of sorted(distance,stable-ID) squared distances times fractional weights, divided by15; this summary reduction is distinct from the ordered coordinate-distance arithmetic.',
        tie_policy='Exact FP64 equality; complete tied stable IDs retained; strict mass1 and boundary mass(15-strict_count)/tie_count; total denominator15.',
        scope='current_reference',query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)),
        reference_ids_ordered_sha256=array_sha256(ri),query_families_sha256=array_sha256(qf),reference_families_sha256=array_sha256(rf),
        provenance=provenance,query_batch_rows=query_batch_rows,reference_chunk_rows=reference_chunk_rows,
        maximum_tied_entries=maximum_tied_entries,peak_intermediate_tied_entries=peak_kept,
        timing=dict(reader_seconds=read_seconds,ordered_distance_seconds=distance_seconds,selection_seconds=selection_seconds,
            elapsed_seconds=time.monotonic()-started),distance_pairs=distance_pairs,
        resource_scope='Includes actual repeated reader passes and JIT compilation if cold; process/supervisor memory and complete occupied cost must be measured separately.')
    validate_architecture_truth(result,qi,ri,15)
    result['rank_truth_identity']=truth_identity(result)
    result['complete_truth_identity']=complete_truth_identity(result)
    return result
