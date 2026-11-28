"""UNADMITTED P1/R4 graph and training-only preprocessing primitives.

Importing loads no corpus. Invoke only from a registered supervised numerical
stage after the independently reviewed A barrier. This module does not search
for relations, select evaluation roles, or read protected outcomes.
"""
from __future__ import annotations

import gzip
import hashlib
import os
from pathlib import Path

import numpy as np


def restore_graph(archive, destination, *, expected_archive_sha256, expected_raw_sha256,
                  expected_raw_bytes):
    """Recover exact existing compressed bytes under the caller's write scope."""
    destination=Path(destination)
    if destination.exists():
        raise FileExistsError('Recovery is a new artifact identity, not an overwrite')
    digest=hashlib.sha256()
    with Path(archive).open('rb') as source:
        for block in iter(lambda:source.read(8*1024**2),b''):digest.update(block)
    if digest.hexdigest()!=expected_archive_sha256:raise ValueError('Archive identity changed')
    temporary=destination.with_name(destination.name+'.restoring')
    digest=hashlib.sha256();count=0
    # Incomplete files remain inside the registered stage scope for review;
    # their existence never substitutes for a completed artifact receipt.
    with gzip.open(archive,'rb') as source,temporary.open('xb') as output:
        for block in iter(lambda:source.read(8*1024**2),b''):
            count+=len(block)
            if count>expected_raw_bytes:raise ValueError('Archive exceeds registered raw size')
            output.write(block);digest.update(block)
        output.flush();os.fsync(output.fileno())
    if count!=expected_raw_bytes or digest.hexdigest()!=expected_raw_sha256:
        raise ValueError('Restored source graph identity mismatch')
    os.replace(temporary,destination)
    fd=os.open(destination.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return dict(path=str(destination),sha256=digest.hexdigest(),bytes=count)


def canonical_edges(sources,targets,weights,n,families):
    """Strict source-weight preservation with declared self/family filtering.

    Canonical order is source then target. Duplicate directed entries are an
    identity error; summing them would silently change the inherited graph.
    """
    sources=np.asarray(sources);targets=np.asarray(targets);weights=np.asarray(weights)
    families=np.asarray(families)
    if not(sources.ndim==targets.ndim==weights.ndim==1 and len(sources)==len(targets)==len(weights)):
        raise ValueError('Malformed graph arrays')
    if sources.dtype.kind not in 'iu' or targets.dtype.kind not in 'iu' or weights.dtype!=np.float32:
        raise ValueError('Expected inherited integer endpoints and FP32 fuzzy weights')
    if families.ndim!=1 or len(families)!=n or n>np.iinfo(np.int32).max or n<1:
        raise ValueError('Graph/family population mismatch')
    if not len(sources):raise ValueError('Empty original source graph')
    if min(sources.min(),targets.min())<0 or max(sources.max(),targets.max())>=n:
        raise ValueError('Graph endpoint outside the registered support')
    if not np.isfinite(weights).all() or np.any(weights<=0):raise ValueError('Nonpositive/nonfinite source relation')
    order=np.lexsort((targets,sources))
    a=sources[order].astype(np.int32,copy=False);b=targets[order].astype(np.int32,copy=False)
    w=weights[order]
    if np.any((a[1:]==a[:-1])&(b[1:]==b[:-1])):raise ValueError('Duplicate original directed relation')
    same_row=a==b;same_family=families[a]==families[b]
    keep=~(same_row|same_family)
    report=dict(original_edges=len(a),original_mass=float(w.sum(dtype=np.float64)),
        self_edges=int(same_row.sum()),same_family_edges_including_self=int(same_family.sum()),
        excluded_mass=float(w[~keep].sum(dtype=np.float64)),
        retained_edges=int(keep.sum()),retained_mass=float(w[keep].sum(dtype=np.float64)),
        weight_policy='Original positive FP32 weights retained exactly; no threshold/renormalization/graph search.')
    if not keep.any():raise ValueError('No legal positive source relation')
    return a[keep],b[keep],w[keep],report


def csr_from_sorted(sources,targets,weights,n):
    """Per-row FP64 CDF; record finite-arithmetic zero-width intervals.

    Cumulative sums start anew for each row to avoid global-prefix subtraction.
    Binary search uses right-side CDF intervals and a53-bit FP64 uniform.
    Tiny positive weights may still receive a zero-width floating interval;
    its actual mass is measured instead of claiming ideal real arithmetic.
    """
    a=np.asarray(sources);b=np.asarray(targets);w=np.asarray(weights)
    if len(a)!=len(b) or len(a)!=len(w) or not len(a):raise ValueError('Empty/malformed positive CSR')
    if a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu' or w.dtype not in (np.float32,np.float64):
        raise ValueError('CSR requires integer IDs and explicit FP32/64 weights')
    if np.any(a[1:]<a[:-1]) or np.any((a[1:]==a[:-1])&(b[1:]<=b[:-1])):
        raise ValueError('CSR input must be unique and source/target sorted')
    if int(a.min())<0 or int(a.max())>=n or not np.isfinite(w).all() or np.any(w<=0):
        raise ValueError('CSR source/weight validation failed')
    degree=np.bincount(a,minlength=n).astype(np.int64)
    offsets=np.empty(n+1,np.int64);offsets[0]=0;np.cumsum(degree,out=offsets[1:])
    mass=np.zeros(n,np.float64);cdf=np.empty(len(w),np.float64)
    plateau_count=0;plateau_mass=0.;max_row_probability_error=0.
    for row in np.flatnonzero(degree):
        lo,hi=int(offsets[row]),int(offsets[row+1]);values=w[lo:hi].astype(np.float64)
        cumulative=np.cumsum(values,dtype=np.float64);mass[row]=cumulative[-1]
        current=cumulative/mass[row];current[-1]=1.
        widths=np.diff(current,prepend=0.)
        if np.any(widths<0):raise ValueError('Nonmonotone row CDF')
        absent=widths==0
        plateau_count+=int(absent.sum());plateau_mass+=float(values[absent].sum(dtype=np.float64))
        max_row_probability_error=max(max_row_probability_error,float(np.abs(widths-values/mass[row]).sum()))
        cdf[lo:hi]=current
    return dict(offsets=offsets,targets=b.astype(np.int32,copy=False),row_cdf=cdf,row_mass=mass,
        maximum_degree=int(degree.max()),finite_cdf=dict(zero_width_edges=plateau_count,
            zero_width_source_mass=plateau_mass,max_row_probability_l1_error=max_row_probability_error,
            arithmetic='Per-row FP64 cumulative sum; right search; final CDF1; actual generator grid separately qualified.'))


def bidirectional_positive_union(sources,targets,n):
    """Deduplicate both directions for exact complement cardinalities only.

    No newly symmetrized edge is used for positive training. Existing source
    CSR remains the source for both directions of runtime exclusion checks.
    """
    a=np.concatenate((sources,targets));b=np.concatenate((targets,sources))
    order=np.lexsort((b,a));a=a[order];b=b[order]
    unique=np.ones(len(a),dtype=bool);unique[1:]=(a[1:]!=a[:-1])|(b[1:]!=b[:-1])
    a=a[unique].astype(np.int32,copy=False);b=b[unique].astype(np.int32,copy=False)
    if np.any(a==b) or len(a) and (int(a.min())<0 or int(a.max())>=n):
        raise ValueError('Union expects self/family-filtered registered positives')
    return a,b


def complement_counts(families,union_sources,union_targets,membership=None,charts=16):
    """Exact allowed set size after family and incoming/outgoing positives.

    Production local membership is top-one. Whole-family counts include self,
    so self is not subtracted twice. Union edges must already exclude families.
    """
    families=np.asarray(families);n=len(families)
    a,b=np.asarray(union_sources),np.asarray(union_targets)
    if np.any(families[a]==families[b]):raise ValueError('Union still contains a forbidden family edge')
    _,inverse,counts=np.unique(families,return_inverse=True,return_counts=True)
    if membership is None:
        allowed=n-counts[inverse]-np.bincount(a,minlength=n)
        result=dict(allowed_counts=allowed.astype(np.int64),family_count=len(counts))
    else:
        membership=np.asarray(membership)
        if membership.shape!=(n,) or membership.dtype.kind not in 'iu' or np.any((membership<0)|(membership>=charts)):
            raise ValueError('Local production requires one valid chart per row')
        sizes=np.bincount(membership,minlength=charts)
        # A family can occupy several charts. Count its exact intersection
        # with each chart rather than subtracting its global multiplicity.
        keys=inverse.astype(np.int64)*charts+membership
        _,family_local,local_sizes=np.unique(keys,return_inverse=True,return_counts=True)
        within=membership[a]==membership[b]
        allowed=sizes[membership]-local_sizes[family_local]-np.bincount(a[within],minlength=n)
        posting_rows=np.argsort(membership,kind='stable').astype(np.int32)
        posting_offsets=np.r_[0,np.cumsum(sizes,dtype=np.int64)]
        result=dict(allowed_counts=allowed.astype(np.int64),membership=membership.astype(np.int32),
                    posting_offsets=posting_offsets,posting_rows=posting_rows,chart_sizes=sizes)
    if np.any(allowed<0):raise ValueError('Negative complement cardinality; union/family mismatch')
    result['empty_complement_records']=int(np.count_nonzero(allowed==0))
    return result


def local_incidence_graph(sources,targets,weights,memberships,*,allow_overlap_fixture=False):
    """Construct alpha_ijc for exact chart/row incidences; top-one production.

    Explicit overlap is accepted only by the synthetic qualification fixture.
    Source graph and complete exclusion graph remain distinct dependencies.
    """
    member=np.asarray(memberships)
    if member.dtype!=np.bool_ or member.ndim!=2 or np.any(member.sum(1)==0):
        raise ValueError('Every source needs a declared nonempty membership set')
    if not allow_overlap_fixture and np.any(member.sum(1)!=1):
        raise ValueError('Only top-one production is registered')
    n,charts=member.shape;a=np.asarray(sources);b=np.asarray(targets);w=np.asarray(weights)
    shared=np.zeros(len(a),np.int16)
    for chart in range(charts):shared+=(member[a,chart]&member[b,chart]).astype(np.int16)
    # Canonical incidence order is chart then source row, even for top-one.
    incidence_rows=[];incidence_charts=[];positive_rows=[];positive_targets=[];positive_weights=[];offset=0
    chart_mass=np.zeros(charts,np.float64)
    for chart in range(charts):
        rows=np.flatnonzero(member[:,chart]);lookup=np.full(n,-1,np.int64);lookup[rows]=offset+np.arange(len(rows))
        keep=member[a,chart]&member[b,chart]
        current=w[keep].astype(np.float64)/shared[keep]
        positive_rows.append(lookup[a[keep]]);positive_targets.append(b[keep]);positive_weights.append(current)
        incidence_rows.append(rows);incidence_charts.append(np.full(len(rows),chart,np.int32))
        chart_mass[chart]=current.sum(dtype=np.float64);offset+=len(rows)
    ia=np.concatenate(positive_rows);ib=np.concatenate(positive_targets);iw=np.concatenate(positive_weights)
    # Original canonical directed edges already order rows/targets inside each
    # chart. Assert the derived order in csr_from_sorted, not a silent merge.
    csr=csr_from_sorted(ia,ib,iw,offset)
    retained=shared>0
    return dict(csr=csr,incidence_rows=np.concatenate(incidence_rows).astype(np.int64),
        incidence_charts=np.concatenate(incidence_charts),chart_mass=chart_mass,
        retained_original_edges=int(retained.sum()),excluded_original_mass=float(w[~retained].sum(dtype=np.float64)),
        retained_original_mass=float(w[retained].sum(dtype=np.float64)),
        zero_positive_incidences=int(np.count_nonzero(csr['row_mass']==0)))


def training_pca(role,dimension=32,chunk_rows=4096):
    """Two-pass FP64 training covariance/eigh and deterministic signs.

    The role object enforces the exact registered source rows. No evaluation
    query, reference or calibration row is requested by this function.
    """
    if dimension!=32 or role.shape[1]!=768 or len(role)<2:raise ValueError('P1 PCA32 training support required')
    mean=np.zeros(768,np.float64)
    for begin in range(0,len(role),chunk_rows):
        mean+=np.asarray(role[begin:begin+chunk_rows],np.float64).sum(axis=0)
    mean/=len(role)
    covariance=np.zeros((768,768),np.float64)
    for begin in range(0,len(role),chunk_rows):
        centered=np.asarray(role[begin:begin+chunk_rows],np.float64)-mean
        covariance+=centered.T@centered
    covariance/=len(role)
    values,vectors=np.linalg.eigh(covariance)
    order=np.argsort(-values,kind='stable')[:dimension];components=vectors[:,order].copy()
    for column in range(dimension):
        largest=int(np.argmax(np.abs(components[:,column])))
        if components[largest,column]<0:components[:,column]*=-1
    if not np.isfinite(components).all() or not np.isfinite(mean).all():raise ValueError('Invalid training PCA')
    return dict(mean=mean,components=components,eigenvalues=values[order],
        full_trace=float(np.trace(covariance)),boundary_eigengap=float(values[order[-1]]-values[np.argsort(-values,kind='stable')[dimension]]),
        arithmetic='Two-pass FP64 covariance divided byN, NumPy eigh, descending eigenvalues; lowest-axis absolute-maximum sign. Degenerate eigenspaces are library-dependent and bound by exact producer bytes.')


def vector_normalization(features,chunk_rows=65536):
    """Full-support FP64 mean/RMS, later frozen as declared FP32 state."""
    if features.ndim!=2 or not len(features):raise ValueError('A complete feature matrix is required')
    mean=np.zeros(features.shape[1],np.float64)
    for start in range(0,len(features),chunk_rows):mean+=np.asarray(features[start:start+chunk_rows],np.float64).sum(0)
    mean/=len(features);squared=0.
    for start in range(0,len(features),chunk_rows):
        centered=np.asarray(features[start:start+chunk_rows],np.float64)-mean
        squared+=float(np.square(centered).sum(dtype=np.float64))
    scale=float(np.sqrt(squared/len(features)))
    if not np.isfinite(mean).all() or not np.isfinite(scale) or scale<=1e-8:raise ValueError('Invalid frozen feature RMS')
    return dict(mean_fp64=mean,vector_rms_fp64=scale,mean_fp32=mean.astype(np.float32),vector_rms_fp32=np.float32(scale))


def kmeanspp_no_lloyd(features,mean,vector_rms,charts=16,seed=8675309):
    """Prescribed first65,536 training records, geometry-dependent seeds.

    CPU NumPy PCG64 and FP64 distance/CDF are explicit seed-stage arithmetic;
    the selected normalized centers are cast toFP32 for affine initialization.
    """
    values=(np.asarray(features[:65536],np.float64)-np.asarray(mean,np.float64))/float(vector_rms)
    if not np.isfinite(values).all() or len(values)<charts:raise ValueError('Invalid seed population')
    generator=np.random.Generator(np.random.PCG64(seed))
    selected=[int(generator.integers(len(values)))];zero_distance_fills=[]
    minimum=np.square(values-values[selected[0]]).sum(1)
    for _ in range(1,charts):
        minimum[selected]=0.;total=float(minimum.sum(dtype=np.float64))
        if total==0:
            used=set(selected);chosen=next(i for i in range(len(values)) if i not in used);zero_distance_fills.append(chosen)
        elif np.isfinite(total) and total>0:
            cdf=np.cumsum(minimum,dtype=np.float64);cdf/=cdf[-1];cdf[-1]=1.
            chosen=int(np.searchsorted(cdf,generator.random(),side='right'))
            if chosen in selected:raise RuntimeError('Finite CDF selected an already chosen seed')
        else:raise ValueError('Invalid seed squared-distance mass')
        selected.append(chosen);minimum=np.minimum(minimum,np.square(values-values[chosen]).sum(1))
    return dict(selected_rows=np.asarray(selected,np.int64),centers=values[selected].astype(np.float32),
                zero_distance_fills=zero_distance_fills,generator_state=generator.bit_generator.state,
                seed=seed,generator='NumPy PCG64',panel_rows=len(values))
