"""UNEXECUTED small numerical fixtures for ordered full-reference truth.

An admitted supervised caller must supply a fresh output scope. No source
datasets, trained models or protected roles are accessed by these fixtures.
Passing them does not establish full-population cost or source-reader parity.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import architecture_truth_v1 as subject
from .durable_common import bind,immutable


def require(condition,message):
    if not condition:
        raise AssertionError(message)


def oracle(q,r,qi,ri,qf,rf):
    """Independent small Python exhaustive reference; no subject selectors."""
    answer=[]
    for i in range(len(q)):
        records=[]
        for j in range(len(r)):
            if ri[j]==qi[i] or rf[j]==qf[i]:
                continue
            delta=float(r[j,0])-float(q[i,0]);distance=delta*delta
            for d in range(1,q.shape[1]):
                delta=float(r[j,d])-float(q[i,d]);distance=distance+delta*delta
            records.append((distance,int(ri[j])))
        records.sort()
        if len(records)<15:
            raise ValueError('Undefined truth')
        cutoff=records[14][0]
        strict=sum(d<cutoff for d,_ in records)
        boundary=sum(d==cutoff for d,_ in records)
        selected=[(d,i,1. if d<cutoff else (15-strict)/boundary) for d,i in records if d<=cutoff]
        answer.append(dict(ids=[i for d,i,w in selected],distances=[d for d,i,w in selected],
            weights=[w for d,i,w in selected],cutoff=cutoff,eligible=len(records),strict=strict,boundary=boundary))
    return answer


def case(dimension):
    rng=np.random.Generator(np.random.PCG64(27310071+dimension))
    r=rng.normal(size=(79,dimension)).astype(np.float32)
    r[11:31]=r[10]
    q=np.stack((r[0],r[10],r[32],r[40])).astype(np.float32)
    ri=np.arange(1000,1079,dtype=np.int64)
    qi=np.asarray([1000,8001,8002,8003],np.int64)
    rf=ri.copy();rf[1:5]=1000
    qf=np.asarray([1000,7001,1032,7003],np.int64)
    return q,r,qi,ri,qf,rf


def calculate(values,*,query_batch=2,reference_chunk=11,bound=10000,provenance=None):
    return subject.build_truth(*values,provenance=provenance or dict(synthetic=True,identity='fixed-fixture-v1'),
        query_batch_rows=query_batch,reference_chunk_rows=reference_chunk,maximum_tied_entries=bound)


def compare(got,expected):
    for q,row in enumerate(expected):
        lo,hi=got['offsets'][q:q+2]
        for name,key in [('ids','ids'),('weights','weights'),('source_distances_squared','distances')]:
            require(np.array_equal(got[name][lo:hi],row[key]),'Exact exhaustive '+name+' differs')
        for name,key in [('cutoff','cutoff'),('eligible_counts','eligible'),
                         ('strict_source_count','strict'),('boundary_source_count','boundary')]:
            require(got[name][q]==row[key],'Exact exhaustive '+name+' differs')
        expected_mean=float(np.sum(np.asarray(row['distances'],np.float64)*np.asarray(row['weights'],np.float64),dtype=np.float64)/15)
        require(got['source_top15_mean_squared_distance'][q]==expected_mean,'Fractional source mean differs')
    require(got['complete_truth_identity']==subject.complete_truth_identity(got),'Complete identity mismatch')


def expect_error(fn,kinds,message):
    try:
        fn()
    except kinds:
        return
    raise AssertionError(message)


def run_fixture_suite(output):
    output=Path(output)
    if output.exists():
        raise ValueError('Fixture output must be new')
    output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();checks=[]
    for dimension in (2,32,768):
        values=case(dimension);expected=oracle(*values)
        got=calculate(values)
        compare(got,expected)
        # Different legal tiles and a different stable-ID row order cannot
        # change the actual truth arrays or exhaustive work count.
        other=calculate(values,query_batch=1,reference_chunk=23)
        compare(other,expected)
        require(got['distance_pairs']==other['distance_pairs']==len(values[0])*len(values[1]),'Exhaustive work count')
        perm=np.arange(len(values[1])-1,-1,-1)
        reordered=(values[0],values[1][perm],values[2],values[3][perm],values[4],values[5][perm])
        compare(calculate(reordered,query_batch=4,reference_chunk=7),expected)
        checks.append(dict(name='ordered_exhaustive_dimension_'+str(dimension),status='passed',
            queries=len(values[0]),references=len(values[1]),complete_truth_identity=got['complete_truth_identity']))

    # All-distance-zero truth must keep every legal tied ID with mass15/N.
    q=np.zeros((2,32),np.float32);r=np.zeros((41,32),np.float32)
    qi=np.asarray([100,200],np.int64);ri=np.arange(100,141,dtype=np.int64)
    qf=np.asarray([100,200],np.int64);rf=ri.copy();rf[1:3]=100
    tied=(q,r,qi,ri,qf,rf);got=calculate(tied,reference_chunk=5)
    compare(got,oracle(*tied))
    require(np.array_equal(np.diff(got['offsets']),[38,41]),'Complete all-tie support lost')
    expect_error(lambda:calculate(tied,bound=20),RuntimeError,'Must stop, never truncate complete ties')
    checks.append(dict(name='complete_ties_and_explicit_working_set_stop',status='passed'))
    require(np.array_equal(got['source_top15_mean_squared_distance'],[0,0]),'Zero source mean')

    r=np.zeros((25,2),np.float32);r[5:,0]=1
    mixed=(np.zeros((1,2),np.float32),r,np.asarray([10000],np.int64),np.arange(25,dtype=np.int64),
        np.asarray([10000],np.int64),np.arange(25,dtype=np.int64))
    got=calculate(mixed,reference_chunk=3)
    require(np.array_equal(got['weights'],[1]*5+[.5]*20),'Literal strict/boundary fractional weights')
    require(got['strict_source_count'][0]==5 and got['boundary_source_count'][0]==20,'Literal mixed counts')
    require(got['source_top15_mean_squared_distance'][0]==2/3,'Literal mixed source mean')
    checks.append(dict(name='literal_mixed_strict_boundary_source_mean',status='passed'))

    zero=np.zeros((1,5),np.float32)
    ordered=subject.ordered_distances(zero,np.asarray([[2**27,1,1,1,1]],np.float32))[0,0]
    require(ordered==float(2**54) and ordered!=float(2**54+4),'Reassociated FP64 substitute was accepted')
    precise=subject.ordered_distances(zero,np.asarray([[4096,1,1,1,1]],np.float32))[0,0]
    require(precise==float(2**24+4) and precise!=float(2**24),'FP32 accumulator substitute was accepted')
    translated=subject.ordered_distances(np.asarray([[2**27,0]],np.float32),np.asarray([[2**27,1]],np.float32))[0,0]
    require(translated==1 and translated!=(float(2**54)+float(2**54+1)-2*float(2**54)),
        'Dot-product cancellation substitute was accepted')
    checks.append(dict(name='literal_fp32_reassociation_and_dot_adversaries',status='passed'))

    values=case(2);buffer=np.empty((23,2),np.float32)
    class ReusedReader:
        def __init__(self,rows):self.rows=rows;self.shape=rows.shape
        def __len__(self):return len(self.rows)
        def __getitem__(self,positions):
            buffer[:len(positions)]=self.rows[positions]
            return buffer[:len(positions)]
    reused=(ReusedReader(values[0]),ReusedReader(values[1]),*values[2:])
    compare(calculate(reused,reference_chunk=11),oracle(*values))
    checks.append(dict(name='query_reference_shared_gather_buffer_ownership',status='passed'))

    # A large early tie group may be pruned only by a later smaller cutoff.
    r=np.ones((61,2),np.float32);r[-16:]=0
    values=(np.zeros((1,2),np.float32),r,np.asarray([10000],np.int64),np.arange(61,dtype=np.int64),
        np.asarray([10000],np.int64),np.arange(61,dtype=np.int64))
    got=calculate(values,reference_chunk=9)
    compare(got,oracle(*values));require(len(got['ids'])==16,'Later cutoff failed to prune')
    expect_error(lambda:calculate(values,reference_chunk=9,bound=20),RuntimeError,'Intermediate bound was silently postponed')
    checks.append(dict(name='monotone_cutoff_and_intermediate_bound',status='passed'))

    values=list(case(2));base=calculate(values)
    for index in range(6):
        malformed=list(values)
        if index in (0,1):malformed[index]=malformed[index].astype(np.float64)
        else:malformed[index]=malformed[index].astype(np.float64)
        expect_error(lambda:calculate(malformed),ValueError,'Noncanonical dtype accepted')
    for index in (0,1):
        malformed=list(values);malformed[index]=malformed[index].copy();malformed[index][0,0]=np.nan
        expect_error(lambda:calculate(malformed),ValueError,'Nonfinite input accepted')
    for index in (2,3):
        malformed=list(values);malformed[index]=malformed[index].copy();malformed[index][1]=malformed[index][0]
        expect_error(lambda:calculate(malformed),ValueError,'Duplicate stable ID accepted')
    malformed=list(values);malformed[4]=malformed[4].copy();malformed[4][0]=123456
    expect_error(lambda:calculate(malformed),ValueError,'Conflicting family accepted')
    malformed=list(values);malformed[5]=np.full(len(values[1]),values[4][0],np.int64)
    expect_error(lambda:calculate(malformed),ValueError,'Fewer than15 eligible references accepted')
    malformed=list(values);malformed[2]=np.asarray([2**63,8001,8002,8003],np.uint64)
    expect_error(lambda:calculate(malformed),ValueError,'Unsigned stable ID overflow accepted')
    for kwargs in [dict(query_batch=0),dict(query_batch=True),dict(query_batch=33),
                   dict(reference_chunk=20001),dict(bound=0)]:
        expect_error(lambda:calculate(values,**kwargs),ValueError,'Invalid tile bound accepted')
    checks.append(dict(name='input_identity_dtype_family_and_bound_guards',status='passed'))

    provenance=dict(synthetic=True,nested=dict(binding='before'))
    got=calculate(values,provenance=provenance);identity=got['complete_truth_identity']
    provenance['nested']['binding']='after'
    require(subject.complete_truth_identity(got)==identity,'Caller metadata mutated saved provenance')
    for key in ('source_distances_squared','weights','query_families_sha256','provenance'):
        changed=dict(got)
        if key in ('source_distances_squared','weights'):
            changed[key]=got[key].copy();changed[key][0]=np.nextafter(changed[key][0],np.inf)
        elif key=='provenance':changed[key]=dict(synthetic=True,different=True)
        else:changed[key]='different-family-hash'
        require(subject.complete_truth_identity(changed)!=identity,'Complete content identity omitted '+key)
    checks.append(dict(name='full_identity_and_copied_provenance',status='passed'))
    result=dict(schema='architecture-truth-fixture-v1',status='passed',checks=checks,
        fixture_groups=len(checks),elapsed_seconds=time.monotonic()-started,
        sources=[bind(Path(subject.__file__)),bind(Path(__file__))],
        scope='Synthetic exact ordered-distance/complete-tie truth only. No source-reader integrity, large-set memory, end-to-end scoring, full-population cost or scientific outcome claim.')
    immutable(output/'report.json',result)
    return result
